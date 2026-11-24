// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! YAML configuration IO with typed failures.
//!
//! [`ConfigValue`] is the dependency-free value tree shared with the model
//! crates: YAML is parsed once into structural values, and callers read fields
//! without depending on a YAML library. A missing or unreadable file is
//! [`ConfigError::Io`]; malformed YAML is [`ConfigError::Parse`]. Writing uses
//! YAML flow style, which round-trips through this loader.

use std::path::Path;

use thiserror::Error;
use yaml_rust2::{Yaml, YamlLoader};

/// Document name reported for in-memory input.
const MEMORY_PATH: &str = "<memory>";

/// A configuration document could not be read or parsed.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum ConfigError {
    /// A file could not be read.
    #[error("failed to read {path}: {message}")]
    Io {
        /// Path that was read.
        path: String,
        /// Operating-system error text.
        message: String,
    },
    /// The YAML document is malformed or cannot be represented.
    #[error("failed to parse YAML in {path}: {message}")]
    Parse {
        /// Path of the document, `<memory>` for in-memory input.
        path: String,
        /// Parser or conversion error text.
        message: String,
    },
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
    /// Float scalar, stored at the port's float32 precision.
    Float(f32),
    /// String scalar.
    String(String),
    /// Sequence of values.
    List(Vec<ConfigValue>),
    /// Mapping in document order.
    Map(Vec<(String, ConfigValue)>),
}

impl ConfigValue {
    /// Value stored under `key` in this mapping.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&ConfigValue> {
        self.as_map()?
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }

    /// Boolean scalar.
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// Integer scalar.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Integer(value) => Some(*value),
            _ => None,
        }
    }

    /// Float32 scalar; integer scalars are not accepted.
    #[must_use]
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Float(value) => Some(*value),
            _ => None,
        }
    }

    /// String scalar.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    /// Sequence of values.
    #[must_use]
    pub fn as_list(&self) -> Option<&[ConfigValue]> {
        match self {
            Self::List(values) => Some(values),
            _ => None,
        }
    }

    fn as_map(&self) -> Option<&[(String, ConfigValue)]> {
        match self {
            Self::Map(entries) => Some(entries),
            _ => None,
        }
    }
}

/// Parse the first YAML document in `text`.
///
/// # Errors
///
/// Returns [`ConfigError::Parse`] for malformed YAML, an empty document, or a
/// value this loader cannot represent (an alias, a non-string key, or a float
/// outside float32 range).
pub fn load_config_str(text: &str) -> Result<ConfigValue, ConfigError> {
    parse_document(text, MEMORY_PATH)
}

/// Read and parse a YAML file.
///
/// # Errors
///
/// Returns [`ConfigError::Io`] when the file cannot be read and
/// [`ConfigError::Parse`] when its content is malformed.
pub fn load_config_file(path: impl AsRef<Path>) -> Result<ConfigValue, ConfigError> {
    let path = path.as_ref();
    let display = path.display().to_string();
    let text = std::fs::read_to_string(path).map_err(|error| ConfigError::Io {
        path: display.clone(),
        message: error.to_string(),
    })?;
    parse_document(&text, &display)
}

fn parse_document(text: &str, path: &str) -> Result<ConfigValue, ConfigError> {
    let documents = YamlLoader::load_from_str(text).map_err(|error| ConfigError::Parse {
        path: path.to_owned(),
        message: error.to_string(),
    })?;
    let Some(root) = documents.first() else {
        return Err(ConfigError::Parse {
            path: path.to_owned(),
            message: "document has no root value".to_owned(),
        });
    };
    from_yaml(root).map_err(|message| ConfigError::Parse {
        path: path.to_owned(),
        message,
    })
}

/// Recursively merge `overlay` into `base`.
///
/// Mappings merge key by key; any other value replaces the base value. Unlike
/// Python's `merge_dict_a_into_b`, an overlay mapping that lands on a base
/// scalar replaces it instead of raising `KeyError`.
pub fn merge_into(base: &mut ConfigValue, overlay: &ConfigValue) {
    match (base, overlay) {
        (ConfigValue::Map(base_entries), ConfigValue::Map(overlay_entries)) => {
            for (key, value) in overlay_entries {
                match base_entries
                    .iter_mut()
                    .find(|(existing, _)| existing == key)
                {
                    Some((_, base_value)) => merge_into(base_value, value),
                    None => base_entries.push((key.clone(), value.clone())),
                }
            }
        }
        (base, overlay) => *base = overlay.clone(),
    }
}

/// Render a value in YAML flow style.
#[must_use]
pub fn to_yaml_string(value: &ConfigValue) -> String {
    let mut output = String::new();
    push_value(value, &mut output);
    output
}

/// Write a value to `path` in YAML flow style.
///
/// The layout differs from Python's block-style `safe_dump`; the parsed values
/// are identical.
///
/// # Errors
///
/// Returns [`ConfigError::Io`] when the file cannot be written.
pub fn write_config_file(value: &ConfigValue, path: impl AsRef<Path>) -> Result<(), ConfigError> {
    let path = path.as_ref();
    let display = path.display().to_string();
    let mut text = to_yaml_string(value);
    text.push('\n');
    std::fs::write(path, text).map_err(|error| ConfigError::Io {
        path: display,
        message: error.to_string(),
    })
}

fn from_yaml(value: &Yaml) -> Result<ConfigValue, String> {
    match value {
        Yaml::Null | Yaml::BadValue => Ok(ConfigValue::Null),
        Yaml::Boolean(value) => Ok(ConfigValue::Bool(*value)),
        Yaml::Integer(value) => Ok(ConfigValue::Integer(*value)),
        Yaml::Real(text) => text
            .parse::<f32>()
            .map(ConfigValue::Float)
            .map_err(|_| format!("{text} is not a float32 number")),
        Yaml::String(text) => Ok(ConfigValue::String(text.clone())),
        Yaml::Array(items) => items
            .iter()
            .map(from_yaml)
            .collect::<Result<Vec<_>, _>>()
            .map(ConfigValue::List),
        Yaml::Hash(entries) => {
            let mut values = Vec::with_capacity(entries.len());
            for (key, item) in entries {
                let key = key
                    .as_str()
                    .ok_or_else(|| format!("mapping key {key:?} is not a string"))?;
                values.push((key.to_owned(), from_yaml(item)?));
            }
            Ok(ConfigValue::Map(values))
        }
        Yaml::Alias(_) => Err("YAML aliases are not supported".to_owned()),
    }
}

fn push_value(value: &ConfigValue, output: &mut String) {
    match value {
        ConfigValue::Null => output.push_str("null"),
        ConfigValue::Bool(value) => output.push_str(if *value { "true" } else { "false" }),
        ConfigValue::Integer(value) => output.push_str(&value.to_string()),
        ConfigValue::Float(value) => output.push_str(&format!("{value:?}")),
        ConfigValue::String(value) => push_quoted(value, output),
        ConfigValue::List(values) => {
            output.push('[');
            for (index, item) in values.iter().enumerate() {
                if index > 0 {
                    output.push_str(", ");
                }
                push_value(item, output);
            }
            output.push(']');
        }
        ConfigValue::Map(entries) => {
            if entries.is_empty() {
                output.push_str("{}");
                return;
            }
            output.push('{');
            for (index, (key, item)) in entries.iter().enumerate() {
                if index > 0 {
                    output.push_str(", ");
                }
                push_quoted(key, output);
                output.push_str(": ");
                push_value(item, output);
            }
            output.push('}');
        }
    }
}

fn push_quoted(text: &str, output: &mut String) {
    output.push('"');
    for character in text.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            character if (character as u32) < 0x20 => {
                output.push_str(&format!("\\u{:04x}", character as u32));
            }
            character => output.push(character),
        }
    }
    output.push('"');
}
