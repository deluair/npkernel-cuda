//! Named numeric columns, with listwise deletion on selected fields only.
use flate2::read::MultiGzDecoder;
use serde_json::Value;
use std::{error::Error, fs::File, io::Read, path::Path};

type InputResult<T> = Result<T, Box<dyn Error>>;

#[derive(Debug)]
pub struct Table {
    pub columns: Vec<Vec<f64>>,
    pub dropped: usize,
}

fn numeric(field: &str) -> InputResult<Option<f64>> {
    let s = field.trim();
    if ["", "NA", "N/A", "NaN", "null", "."]
        .iter()
        .any(|v| s.eq_ignore_ascii_case(v))
    {
        return Ok(None);
    }
    let value: f64 = s.parse()?;
    if !value.is_finite() {
        return Err("infinite numeric field".into());
    }
    Ok(Some(value))
}

impl Table {
    /// Headerless CSV when names is empty. JSON requires a named array of records.
    pub fn read(path: impl AsRef<Path>, names: &[&str]) -> InputResult<Self> {
        let path = path.as_ref();
        let file = File::open(path)?;
        let gz = path.extension().is_some_and(|s| s == "gz");
        let reader: Box<dyn Read> = if gz {
            Box::new(MultiGzDecoder::new(file))
        } else {
            Box::new(file)
        };
        let ext = if gz {
            path.with_extension("")
        } else {
            path.to_owned()
        };
        if ext.extension().is_some_and(|s| s == "json") {
            Self::json(reader, names)
        } else {
            Self::csv(reader, names)
        }
    }
    fn append(&mut self, row: &[Option<f64>]) -> InputResult<()> {
        if self.columns.is_empty() {
            self.columns = vec![Vec::new(); row.len()]
        }
        if row.len() != self.columns.len() {
            return Err("inconsistent row width".into());
        }
        if row.contains(&None) {
            self.dropped += 1
        } else {
            for (v, x) in self.columns.iter_mut().zip(row) {
                v.push(x.unwrap())
            }
        }
        Ok(())
    }
    fn finish(self) -> InputResult<Self> {
        if self.columns.first().is_none_or(Vec::is_empty) {
            return Err("no complete observations".into());
        }
        Ok(self)
    }
    pub fn csv(reader: impl Read, names: &[&str]) -> InputResult<Self> {
        let mut csv = csv::ReaderBuilder::new()
            .has_headers(!names.is_empty())
            .trim(csv::Trim::All)
            .from_reader(reader);
        let mut indices = Vec::new();
        if !names.is_empty() {
            let header = csv.headers()?;
            for name in names {
                let mut hits = header.iter().enumerate().filter(|(_, s)| s == name);
                indices.push(
                    hits.next()
                        .ok_or_else(|| format!("missing CSV column {name}"))?
                        .0,
                );
                if hits.next().is_some() {
                    return Err(format!("ambiguous CSV column {name}").into());
                }
            }
        }
        let mut table = Self {
            columns: vec![],
            dropped: 0,
        };
        let mut row = Vec::new();
        let mut record = csv::StringRecord::new();
        while csv.read_record(&mut record)? {
            if indices.is_empty() {
                indices.extend(0..record.len())
            }
            row.clear();
            for &i in &indices {
                row.push(numeric(&record[i])?)
            }
            table.append(&row)?;
        }
        table.finish()
    }
    pub fn json(reader: impl Read, names: &[&str]) -> InputResult<Self> {
        if names.is_empty() {
            return Err("JSON requires named columns".into());
        }
        let data: Value = serde_json::from_reader(reader)?;
        let mut table = Self {
            columns: vec![],
            dropped: 0,
        };
        let mut row = Vec::new();
        for obj in data.as_array().ok_or("expected JSON array")? {
            let obj = obj.as_object().ok_or("expected JSON record")?;
            row.clear();
            for name in names {
                row.push(match obj.get(*name) {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => numeric(s)?,
                    Some(Value::Number(n)) => Some(n.as_f64().ok_or("invalid number")?),
                    _ => return Err("expected numeric field".into()),
                })
            }
            table.append(&row)?;
        }
        table.finish()
    }
}
