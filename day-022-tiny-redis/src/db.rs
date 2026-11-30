//! The keyspace: a single in-memory database holding typed values.

use std::collections::{HashMap, VecDeque};

use indexmap::IndexMap;

use crate::resp::Value;

/// A value stored under a key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Object {
    Str(Vec<u8>),
    List(VecDeque<Vec<u8>>),
    Hash(IndexMap<Vec<u8>, Vec<u8>>),
}

impl Object {
    /// The name reported by the TYPE command.
    pub fn type_name(&self) -> &'static str {
        match self {
            Object::Str(_) => "string",
            Object::List(_) => "list",
            Object::Hash(_) => "hash",
        }
    }
}

/// The error reply for using a command on a key of another type.
pub fn wrongtype() -> Value {
    Value::error("WRONGTYPE Operation against a key holding the wrong kind of value")
}

#[derive(Default)]
pub struct Db {
    map: HashMap<Vec<u8>, Object>,
}

impl Db {
    pub fn new() -> Db {
        Db::default()
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn exists(&mut self, key: &[u8]) -> bool {
        self.map.contains_key(key)
    }

    /// Stores `obj` under `key`, replacing any previous value of any type.
    pub fn insert(&mut self, key: Vec<u8>, obj: Object) {
        self.map.insert(key, obj);
    }

    /// Removes a key. Returns whether it existed.
    pub fn remove(&mut self, key: &[u8]) -> bool {
        self.map.remove(key).is_some()
    }

    pub fn get_obj_mut(&mut self, key: &[u8]) -> Option<&mut Object> {
        self.map.get_mut(key)
    }

    pub fn get_obj(&mut self, key: &[u8]) -> Option<&Object> {
        self.map.get(key)
    }

    /// Looks up a string value; a key of another type yields a WRONGTYPE error.
    pub fn get_str_mut(&mut self, key: &[u8]) -> Result<Option<&mut Vec<u8>>, Value> {
        match self.get_obj_mut(key) {
            None => Ok(None),
            Some(Object::Str(s)) => Ok(Some(s)),
            Some(_) => Err(wrongtype()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_get_remove() {
        let mut db = Db::new();
        assert!(db.is_empty());
        db.insert(b"a".to_vec(), Object::Str(b"1".to_vec()));
        assert_eq!(db.len(), 1);
        assert!(db.exists(b"a"));
        assert_eq!(db.get_obj(b"a"), Some(&Object::Str(b"1".to_vec())));
        assert!(db.remove(b"a"));
        assert!(!db.remove(b"a"));
        assert!(!db.exists(b"a"));
    }

    #[test]
    fn insert_replaces_across_types() {
        let mut db = Db::new();
        db.insert(b"k".to_vec(), Object::List(VecDeque::new()));
        db.insert(b"k".to_vec(), Object::Str(b"v".to_vec()));
        assert_eq!(db.get_obj(b"k").unwrap().type_name(), "string");
    }

    #[test]
    fn typed_lookup_reports_wrongtype() {
        let mut db = Db::new();
        db.insert(b"l".to_vec(), Object::List(VecDeque::new()));
        db.insert(b"s".to_vec(), Object::Str(b"x".to_vec()));
        assert_eq!(db.get_str_mut(b"l").unwrap_err(), wrongtype());
        assert_eq!(db.get_str_mut(b"nope").unwrap(), None);
        assert_eq!(db.get_str_mut(b"s").unwrap().unwrap(), &mut b"x".to_vec());
    }

    #[test]
    fn type_names() {
        assert_eq!(Object::Str(vec![]).type_name(), "string");
        assert_eq!(Object::List(VecDeque::new()).type_name(), "list");
        assert_eq!(Object::Hash(IndexMap::new()).type_name(), "hash");
    }
}
