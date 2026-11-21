// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Path-aware, strict access to a parsed YAML tree.

use yaml_rust2::{Yaml, YamlLoader};

use crate::error::ConfigError;

/// A YAML document loaded for typed access.
#[derive(Clone, Debug)]
pub struct Document {
    root: Yaml,
    path: String,
}

impl Document {
    /// Parse the first YAML document in `text`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Yaml`] for malformed input and
    /// [`ConfigError::EmptyDocument`] when no document is present.
    pub fn parse(text: &str, path: &str) -> Result<Self, ConfigError> {
        let mut documents = YamlLoader::load_from_str(text).map_err(|error| ConfigError::Yaml {
            path: path.to_owned(),
            message: error.to_string(),
        })?;
        if documents.is_empty() {
            return Err(ConfigError::EmptyDocument {
                path: path.to_owned(),
            });
        }
        Ok(Self {
            root: documents.remove(0),
            path: path.to_owned(),
        })
    }

    /// The document root.
    pub fn root(&self) -> Node<'_> {
        Node {
            path: String::new(),
            value: &self.root,
            document: &self.path,
        }
    }
}

/// A node in a YAML document together with its dotted path.
#[derive(Clone, Debug)]
pub struct Node<'a> {
    path: String,
    value: &'a Yaml,
    document: &'a str,
}

impl<'a> Node<'a> {
    /// Raw YAML value.
    pub fn value(&self) -> &'a Yaml {
        self.value
    }

    /// Dotted path of this node.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Name of the node's YAML type, for diagnostics.
    pub fn kind(&self) -> &'static str {
        match self.value {
            Yaml::Real(_) => "float",
            Yaml::Integer(_) => "integer",
            Yaml::String(_) => "string",
            Yaml::Boolean(_) => "boolean",
            Yaml::Array(_) => "list",
            Yaml::Hash(_) => "mapping",
            Yaml::Alias(_) => "alias",
            Yaml::Null | Yaml::BadValue => "null",
        }
    }

    /// Whether the node is YAML null.
    pub fn is_null(&self) -> bool {
        self.value.is_null()
    }

    fn child(&self, key: &str) -> Node<'a> {
        let path = if self.path.is_empty() {
            key.to_owned()
        } else {
            format!("{}.{key}", self.path)
        };
        Node {
            path,
            value: self.value,
            document: self.document,
        }
    }

    /// Convert a non-mapping node into an error.
    pub fn expect_map(&self) -> Result<(), ConfigError> {
        if self.value.as_hash().is_some() {
            return Ok(());
        }
        Err(ConfigError::Type {
            path: self.path.clone(),
            expected: "mapping",
            got: self.kind(),
        })
    }

    /// Mapping entries in document order.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Type`] when the node is not a mapping and
    /// [`ConfigError::InvalidValue`] when a key is not a string.
    pub fn entries(&self) -> Result<Vec<(String, Node<'a>)>, ConfigError> {
        let hash = self.value.as_hash().ok_or_else(|| ConfigError::Type {
            path: self.path.clone(),
            expected: "mapping",
            got: self.kind(),
        })?;
        let mut entries = Vec::with_capacity(hash.len());
        for (key, value) in hash {
            let key = key.as_str().ok_or_else(|| ConfigError::InvalidValue {
                path: self.path.clone(),
                message: format!("mapping key {key:?} is not a string"),
            })?;
            let mut path = self.path.clone();
            if !path.is_empty() {
                path.push('.');
            }
            path.push_str(key);
            entries.push((
                key.to_owned(),
                Node {
                    path,
                    value,
                    document: self.document,
                },
            ));
        }
        Ok(entries)
    }

    /// Look up an optional key.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Type`] when the node is not a mapping.
    pub fn get(&self, key: &str) -> Result<Option<Node<'a>>, ConfigError> {
        let hash = self.value.as_hash().ok_or_else(|| ConfigError::Type {
            path: self.path.clone(),
            expected: "mapping",
            got: self.kind(),
        })?;
        let mut probe = self.child(key);
        match hash.get(&Yaml::String(key.to_owned())) {
            Some(value) => {
                probe.value = value;
                Ok(Some(probe))
            }
            None => Ok(None),
        }
    }

    /// Look up a required key.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::MissingField`] when absent.
    pub fn require(&self, key: &str) -> Result<Node<'a>, ConfigError> {
        self.get(key)?.ok_or_else(|| ConfigError::MissingField {
            path: self.child(key).path,
        })
    }

    /// Reject any key outside `allowed`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::UnknownKey`] naming the first unknown key in
    /// document order.
    pub fn deny_unknown(&self, allowed: &[&str]) -> Result<(), ConfigError> {
        for (key, _) in self.entries()? {
            if !allowed.contains(&key.as_str()) {
                return Err(ConfigError::UnknownKey {
                    path: if self.path.is_empty() {
                        "<root>".to_owned()
                    } else {
                        self.path.clone()
                    },
                    key,
                });
            }
        }
        Ok(())
    }

    /// Scalar string.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Type`] when the node is not a string.
    pub fn str(&self) -> Result<&'a str, ConfigError> {
        self.value.as_str().ok_or_else(|| ConfigError::Type {
            path: self.path.clone(),
            expected: "string",
            got: self.kind(),
        })
    }

    /// Scalar boolean.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Type`] when the node is not a boolean.
    pub fn bool(&self) -> Result<bool, ConfigError> {
        self.value.as_bool().ok_or_else(|| ConfigError::Type {
            path: self.path.clone(),
            expected: "boolean",
            got: self.kind(),
        })
    }

    /// Scalar integer.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Type`] when the node is not an integer.
    pub fn i64(&self) -> Result<i64, ConfigError> {
        self.value.as_i64().ok_or_else(|| ConfigError::Type {
            path: self.path.clone(),
            expected: "integer",
            got: self.kind(),
        })
    }

    /// Scalar integer converted to `usize`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::InvalidValue`] for negative values.
    pub fn usize(&self) -> Result<usize, ConfigError> {
        let value = self.i64()?;
        usize::try_from(value).map_err(|_| ConfigError::InvalidValue {
            path: self.path.clone(),
            message: format!("{value} is negative"),
        })
    }

    /// Scalar float.
    ///
    /// Accepts integer nodes and numeric strings: cuRobo's loader installs a
    /// YAML float resolver that reads values such as `1e-3` as floats, and
    /// integer literals such as `0` appear in sphere centers.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Type`] when the node is not numeric and
    /// [`ConfigError::InvalidValue`] when the value is not finite.
    pub fn f32(&self) -> Result<f32, ConfigError> {
        let value = match self.value {
            Yaml::Integer(value) => *value as f32,
            Yaml::Real(text) => text.parse::<f32>().map_err(|_| ConfigError::InvalidValue {
                path: self.path.clone(),
                message: format!("{text} is not a finite number"),
            })?,
            Yaml::String(text) => text.parse::<f32>().map_err(|_| ConfigError::Type {
                path: self.path.clone(),
                expected: "float",
                got: "string",
            })?,
            _ => {
                return Err(ConfigError::Type {
                    path: self.path.clone(),
                    expected: "float",
                    got: self.kind(),
                });
            }
        };
        if !value.is_finite() {
            return Err(ConfigError::InvalidValue {
                path: self.path.clone(),
                message: "value is not finite".to_owned(),
            });
        }
        Ok(value)
    }

    /// Optional scalar float with `null` mapped to `None`.
    ///
    /// # Errors
    ///
    /// Same as [`Node::f32`].
    pub fn opt_f32(&self) -> Result<Option<f32>, ConfigError> {
        if self.is_null() {
            return Ok(None);
        }
        self.f32().map(Some)
    }

    /// Sequence values.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Type`] when the node is not a sequence.
    pub fn values(&self) -> Result<Vec<Node<'a>>, ConfigError> {
        let array = self.value.as_vec().ok_or_else(|| ConfigError::Type {
            path: self.path.clone(),
            expected: "list",
            got: self.kind(),
        })?;
        Ok(array
            .iter()
            .enumerate()
            .map(|(index, value)| Node {
                path: format!("{}[{index}]", self.path),
                value,
                document: self.document,
            })
            .collect())
    }

    /// Sequence of strings.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Type`] when the node is not a sequence of
    /// strings.
    pub fn strings(&self) -> Result<Vec<String>, ConfigError> {
        self.values()?
            .into_iter()
            .map(|value| value.str().map(str::to_owned))
            .collect()
    }

    /// Sequence of floats.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Type`] when the node is not a sequence of
    /// numbers.
    pub fn floats(&self) -> Result<Vec<f32>, ConfigError> {
        self.values()?
            .into_iter()
            .map(|value| value.f32())
            .collect()
    }

    /// Sequence of `n` floats.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::LengthMismatch`] when the sequence has any other
    /// length.
    pub fn floats_n<const N: usize>(&self) -> Result<[f32; N], ConfigError> {
        let values = self.floats()?;
        if values.len() != N {
            return Err(ConfigError::LengthMismatch {
                what: "list",
                expected_name: "the required shape",
                expected: N,
                got: values.len(),
            });
        }
        let mut out = [0.0; N];
        out.copy_from_slice(&values);
        Ok(out)
    }

    /// Sequence of `n` strings.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::LengthMismatch`] when the sequence has any other
    /// length.
    pub fn strings_n<const N: usize>(&self) -> Result<[String; N], ConfigError> {
        let values = self.strings()?;
        if values.len() != N {
            return Err(ConfigError::LengthMismatch {
                what: "list",
                expected_name: "the required shape",
                expected: N,
                got: values.len(),
            });
        }
        let mut iter = values.into_iter();
        Ok(std::array::from_fn(|_| {
            iter.next().expect("length checked above")
        }))
    }

    fn prefixed(&self, key: &str) -> String {
        if self.path.is_empty() {
            key.to_owned()
        } else {
            format!("{}.{key}", self.path)
        }
    }

    /// Optional sequence of strings.
    ///
    /// # Errors
    ///
    /// Same as [`Node::strings`].
    pub fn opt_strings(&self, key: &str) -> Result<Option<Vec<String>>, ConfigError> {
        match self.get(key)? {
            None => Ok(None),
            Some(node) if node.is_null() => Ok(None),
            Some(node) => node.strings().map(Some),
        }
    }

    /// Optional sequence of floats.
    ///
    /// # Errors
    ///
    /// Same as [`Node::floats`].
    pub fn opt_floats(&self, key: &str) -> Result<Option<Vec<f32>>, ConfigError> {
        match self.get(key)? {
            None => Ok(None),
            Some(node) if node.is_null() => Ok(None),
            Some(node) => node.floats().map(Some),
        }
    }

    /// Optional scalar string.
    ///
    /// # Errors
    ///
    /// Same as [`Node::str`].
    pub fn opt_str(&self, key: &str) -> Result<Option<&'a str>, ConfigError> {
        match self.get(key)? {
            None => Ok(None),
            Some(node) if node.is_null() => Ok(None),
            Some(node) => node.str().map(Some),
        }
    }

    /// Optional scalar boolean.
    ///
    /// # Errors
    ///
    /// Same as [`Node::bool`].
    pub fn opt_bool(&self, key: &str) -> Result<Option<bool>, ConfigError> {
        match self.get(key)? {
            None => Ok(None),
            Some(node) if node.is_null() => Ok(None),
            Some(node) => node.bool().map(Some),
        }
    }

    /// Optional scalar integer.
    ///
    /// # Errors
    ///
    /// Same as [`Node::i64`].
    pub fn opt_i64(&self, key: &str) -> Result<Option<i64>, ConfigError> {
        match self.get(key)? {
            None => Ok(None),
            Some(node) if node.is_null() => Ok(None),
            Some(node) => node.i64().map(Some),
        }
    }

    /// Optional scalar float.
    ///
    /// # Errors
    ///
    /// Same as [`Node::f32`].
    pub fn get_f32(&self, key: &str) -> Result<Option<f32>, ConfigError> {
        self.get(key)?.map_or(Ok(None), |node| node.opt_f32())
    }

    /// Path of a child key.
    pub fn child_path(&self, key: &str) -> String {
        self.prefixed(key)
    }

    /// Copy this node into a dependency-free value tree.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::InvalidValue`] for non-string mapping keys and
    /// [`ConfigError::InvalidValue`] for aliases and non-finite numbers.
    pub fn config_value(&self) -> Result<ConfigValue, ConfigError> {
        match self.value {
            Yaml::Null | Yaml::BadValue => Ok(ConfigValue::Null),
            Yaml::Boolean(value) => Ok(ConfigValue::Bool(*value)),
            Yaml::Integer(value) => Ok(ConfigValue::Integer(*value)),
            Yaml::Real(text) => Ok(ConfigValue::Float(text.parse::<f32>().map_err(|_| {
                ConfigError::InvalidValue {
                    path: self.path.clone(),
                    message: format!("{text} is not a floating-point number"),
                }
            })?)),
            Yaml::String(text) => Ok(ConfigValue::String(text.clone())),
            Yaml::Array(_) => Ok(ConfigValue::List(
                self.values()?
                    .into_iter()
                    .map(|value| value.config_value())
                    .collect::<Result<_, _>>()?,
            )),
            Yaml::Hash(_) => Ok(ConfigValue::Map(
                self.entries()?
                    .into_iter()
                    .map(|(key, value)| Ok((key, value.config_value()?)))
                    .collect::<Result<_, ConfigError>>()?,
            )),
            Yaml::Alias(_) => Err(ConfigError::InvalidValue {
                path: self.path.clone(),
                message: "YAML aliases are not supported".to_owned(),
            }),
        }
    }

    /// Source document path.
    #[allow(dead_code)]
    pub fn document(&self) -> &'a str {
        self.document
    }
}

/// A dependency-free copy of a YAML value.
#[derive(Clone, Debug, PartialEq)]
pub enum ConfigValue {
    /// YAML null.
    Null,
    /// Boolean scalar.
    Bool(bool),
    /// Integer scalar.
    Integer(i64),
    /// Float scalar.
    Float(f32),
    /// String scalar.
    String(String),
    /// Sequence of values.
    List(Vec<ConfigValue>),
    /// Mapping in document order.
    Map(Vec<(String, ConfigValue)>),
}
