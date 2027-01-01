//! Checks tool arguments against the input schema that the tool advertises, so that both always agree.

use serde_json::{Map, Value};

/// Every schema keyword that [`check`] understands. A test keeps the advertised schemas within this list.
#[cfg(test)]
pub(crate) const KEYWORDS: [&str; 8] = [
    "type",
    "description",
    "default",
    "enum",
    "minimum",
    "maximum",
    "minItems",
    "items",
];

/// Arguments that fit the schema of their tool, with the advertised defaults filled in.
pub(crate) struct Arguments(Map<String, Value>);

impl Arguments {
    pub(crate) fn text(&self, name: &str) -> Option<&str> {
        self.0.get(name)?.as_str()
    }

    /// For required arguments and those with a default.
    pub(crate) fn expect_text(&self, name: &str) -> &str {
        self.text(name).unwrap_or_default()
    }

    /// Text that is missing or blank is `None`.
    pub(crate) fn non_blank(&self, name: &str) -> Option<&str> {
        self.text(name).map(str::trim).filter(|s| !s.is_empty())
    }

    pub(crate) fn flag(&self, name: &str) -> bool {
        self.0.get(name).and_then(Value::as_bool).unwrap_or(false)
    }

    pub(crate) fn number(&self, name: &str) -> Option<u64> {
        self.0.get(name)?.as_u64()
    }

    /// A count that is too large for `usize` becomes the largest one: agents send `i64::MAX` for "all".
    pub(crate) fn count(&self, name: &str) -> Option<usize> {
        let number = self.number(name)?;
        Some(usize::try_from(number).unwrap_or(usize::MAX))
    }

    /// Like [`Self::count`], for sizes in pixels and columns.
    pub(crate) fn size(&self, name: &str) -> Option<u32> {
        let number = self.number(name)?;
        Some(u32::try_from(number).unwrap_or(u32::MAX))
    }

    pub(crate) fn fraction(&self, name: &str) -> Option<f32> {
        self.0.get(name)?.as_f64().map(|n| n as f32)
    }

    pub(crate) fn texts(&self, name: &str) -> Vec<String> {
        let items = self.0.get(name).and_then(Value::as_array);
        let texts = items.into_iter().flatten().filter_map(Value::as_str);
        texts.map(str::to_string).collect()
    }
}

/// Returns a sentence that tells the agent what to change if `given` does not fit `schema`.
///
/// Some differences between clients are accepted: `null` for an argument that is left out, `2.0` for `2`, and
/// enum values in another letter case.
pub(crate) fn check(schema: &Value, given: &Map<String, Value>) -> Result<Arguments, String> {
    let empty = Map::new();
    let known = schema["properties"].as_object().unwrap_or(&empty);
    if let Some(name) = given.keys().find(|name| !known.contains_key(*name)) {
        let names: Vec<_> = known.keys().map(|name| format!("`{name}`")).collect();
        return Err(match names.as_slice() {
            [] => format!("unknown argument `{name}`: this tool takes none"),
            names => format!("unknown argument `{name}`; expected {}", names.join(", ")),
        });
    }
    let required = schema["required"].as_array();
    let is_required = |name: &String| required.is_some_and(|all| all.iter().any(|r| r == name));
    let mut checked = Map::new();
    for (name, rules) in known {
        let value = match given.get(name).filter(|value| !value.is_null()) {
            Some(value) => check_value(name, rules, value).map_err(|problem| {
                let help = rules["description"].as_str().unwrap_or_default();
                format!("{problem}, got {}. {help}", shorten(value))
            })?,
            None if is_required(name) => {
                return Err(format!("missing required argument `{name}`"));
            }
            None => match rules.get("default") {
                Some(default) => default.clone(),
                None => continue,
            },
        };
        checked.insert(name.clone(), value);
    }
    Ok(Arguments(checked))
}

/// Returns the value in the form that the tools expect, or what is wrong with it.
fn check_value(name: &str, rules: &Value, value: &Value) -> Result<Value, String> {
    let wrong_type = |expected: &str| format!("`{name}` must be {expected}");
    match rules["type"].as_str() {
        Some("string") => {
            let text = value.as_str().ok_or_else(|| wrong_type("a string"))?;
            let Some(choices) = rules["enum"].as_array() else {
                return Ok(value.clone());
            };
            let is_meant = |choice: &&Value| {
                choice
                    .as_str()
                    .is_some_and(|c| c.eq_ignore_ascii_case(text))
            };
            choices.iter().find(is_meant).cloned().ok_or_else(|| {
                let choices: Vec<_> = choices.iter().filter_map(Value::as_str).collect();
                format!("`{name}` must be one of {}", choices.join(", "))
            })
        }
        Some("boolean") if value.is_boolean() => Ok(value.clone()),
        Some("boolean") => Err(wrong_type("true or false")),
        Some("integer") => {
            let number = value
                .as_f64()
                .filter(|n| n.fract() == 0.0)
                .ok_or_else(|| wrong_type("a whole number"))?;
            check_range(name, rules, number)?;
            Ok(if value.is_u64() || value.is_i64() {
                value.clone()
            } else if number < 0.0 {
                Value::from(number as i64)
            } else {
                // `2.0`, or a number beyond every integer type, which becomes the largest one.
                Value::from(number as u64)
            })
        }
        Some("number") => {
            let number = value.as_f64().ok_or_else(|| wrong_type("a number"))?;
            check_range(name, rules, number)?;
            Ok(value.clone())
        }
        Some("array") => {
            let items = value.as_array().ok_or_else(|| wrong_type("an array"))?;
            let min = rules["minItems"].as_u64().unwrap_or(0);
            if (items.len() as u64) < min {
                return Err(wrong_type(&format!("an array with at least {min} entry")));
            }
            let check_item =
                |(i, item)| check_value(&format!("{name}[{i}]"), &rules["items"], item);
            items.iter().enumerate().map(check_item).collect()
        }
        _ => Ok(value.clone()),
    }
}

fn check_range(name: &str, rules: &Value, number: f64) -> Result<(), String> {
    let (min, max) = (rules["minimum"].as_f64(), rules["maximum"].as_f64());
    if min.map_or(true, |min| number >= min) && max.map_or(true, |max| number <= max) {
        return Ok(());
    }
    Err(match (min, max) {
        (Some(min), Some(max)) => format!("`{name}` must be between {min} and {max}"),
        (Some(min), None) => format!("`{name}` must be at least {min}"),
        _ => format!("`{name}` must be at most {}", max.unwrap_or_default()),
    })
}

/// The start of a wrong value is enough to recognise it.
fn shorten(value: &Value) -> String {
    const MAX_CHARS: usize = 80;
    let text = value.to_string();
    match text.char_indices().nth(MAX_CHARS) {
        Some((at, _)) => format!("{}...", &text[..at]),
        None => text,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::tool_definitions;

    fn schema(tool: &str) -> &'static Value {
        let tools = tool_definitions().as_array().unwrap();
        &tools.iter().find(|t| t["name"] == tool).unwrap()["inputSchema"]
    }

    fn check_json(tool: &str, given: Value) -> Result<Arguments, String> {
        check(schema(tool), given.as_object().unwrap())
    }

    #[test]
    fn schemas_use_only_rules_that_are_checked() {
        for tool in tool_definitions().as_array().unwrap() {
            let schema = tool["inputSchema"].as_object().unwrap();
            assert_eq!(schema["type"], "object");
            assert_eq!(schema["additionalProperties"], false);
            for key in schema.keys() {
                let known = ["type", "properties", "required", "additionalProperties"];
                assert!(known.contains(&key.as_str()), "{key}");
            }
            for (name, rules) in schema["properties"].as_object().unwrap() {
                let mut all = vec![rules];
                all.extend(rules.get("items"));
                for rules in all {
                    for key in rules.as_object().unwrap().keys() {
                        assert!(KEYWORDS.contains(&key.as_str()), "{name}: {key}");
                    }
                }
                // A default that breaks its own rules would reach the tool unchecked.
                if let Some(default) = rules.get("default") {
                    assert_eq!(check_value(name, rules, default).as_ref(), Ok(default));
                }
            }
        }
    }

    #[test]
    fn wrong_arguments_are_refused_by_name() {
        for (tool, given, problem) in [
            ("picgrep_search", json!({"query":"red"}), "`paths`"),
            ("picgrep_search", json!({"paths":[]}), "`paths`"),
            ("picgrep_search", json!({"paths":"photos"}), "`paths`"),
            ("picgrep_search", json!({"paths":["a", 5]}), "`paths[1]`"),
            (
                "picgrep_search",
                json!({"paths":["a"],"query":5}),
                "`query`",
            ),
            (
                "picgrep_search",
                json!({"paths":["a"],"limit":"2"}),
                "`limit`",
            ),
            (
                "picgrep_search",
                json!({"paths":["a"],"limit":-1}),
                "`limit`",
            ),
            (
                "picgrep_search",
                json!({"paths":["a"],"limit":1.5}),
                "`limit`",
            ),
            ("picgrep_search", json!({"paths":["a"],"top":0}), "`top`"),
            (
                "picgrep_search",
                json!({"paths":["a"],"exclude":"*.jpg"}),
                "`exclude`",
            ),
            (
                "picgrep_search",
                json!({"paths":["a"],"recursive":"no"}),
                "`recursive`",
            ),
            (
                "picgrep_search",
                json!({"paths":["a"],"pathsOnly":true}),
                "`pathsOnly`",
            ),
            ("picgrep_models", json!({"x":1}), "`x`"),
            (
                "picgrep_add_pack",
                json!({"id":"a/b","from":"m","classes":["a",5]}),
                "`classes[1]`",
            ),
            (
                "picgrep_add_pack",
                json!({"id":"a/b","from":"m","role":"clip"}),
                "`role`",
            ),
            (
                "picgrep_add_pack",
                json!({"id":"a/b","from":"m","conf":1.1}),
                "`conf`",
            ),
            (
                "picgrep_add_pack",
                json!({"id":"a/b","from":"m","input_size":8193}),
                "`input_size`",
            ),
            (
                "picgrep_add_pack",
                json!({"id":"a/b","from":"m","input_size":4294967936u64}),
                "`input_size`",
            ),
        ] {
            let error = check_json(tool, given.clone()).err();
            let error = error.unwrap_or_else(|| panic!("accepted {given}"));
            assert!(error.contains(problem), "{given}: {error}");
        }
    }

    #[test]
    fn harmless_differences_between_clients_are_accepted() {
        let given = json!({"paths":["a"], "query":null, "limit":2.0, "top":null});
        let args = check_json("picgrep_search", given).unwrap();
        assert_eq!(args.count("limit"), Some(2));
        assert_eq!(args.count("top"), None);
        assert_eq!(args.text("query"), None);
        // Defaults come from the schema.
        assert!(args.flag("recursive") && !args.flag("no_cache"));

        let given = json!({"id":"a/b","from":"m","role":"Classifier","scale":"RAW255"});
        let args = check_json("picgrep_add_pack", given).unwrap();
        assert_eq!(args.expect_text("role"), "classifier");
        assert_eq!(args.expect_text("scale"), "raw255");
        assert_eq!(args.expect_text("color_order"), "rgb");
        assert_eq!(args.fraction("conf"), Some(0.35));
    }

    #[test]
    fn huge_numbers_mean_no_limit() {
        for huge in [json!(i64::MAX), json!(u64::MAX), json!(1e300)] {
            let given = json!({"paths":["a"],"query":"red","limit":huge,"top":huge});
            let args = check_json("picgrep_search", given).unwrap();
            for name in ["limit", "top"] {
                assert!(args.count(name) >= usize::try_from(i64::MAX).ok(), "{huge}");
            }
        }
        // Without loss, although a floating point number cannot hold it.
        let odd = json!({"paths":["a"],"limit":9_007_199_254_740_993u64});
        let args = check_json("picgrep_search", odd).unwrap();
        assert_eq!(args.number("limit"), Some(9_007_199_254_740_993));

        let given = json!({"paths":["a"],"query":"red","output_path":"s.png","columns":i64::MAX});
        let args = check_json("picgrep_contact_sheet", given).unwrap();
        assert_eq!(args.size("columns"), Some(u32::MAX));
    }
}
