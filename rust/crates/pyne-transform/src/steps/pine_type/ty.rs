//! The type of an expression as the walk hands it around.

use std::ops::Deref;
use std::rc::Rc;

use crate::pine_type_rules::{
    BOOL, COLOR, FLOAT, INT, OBJECT, STR, TYPELESS, UNCHECKED, UNKNOWN, VOID,
};

/// A type in its spelling: a one-character type is a constant, any other is shared, so
/// neither is copied with the value it belongs to.
#[derive(Clone, Debug)]
pub enum Ty {
    Plain(&'static str),
    Shaped(Rc<str>),
}

impl Ty {
    pub fn as_str(&self) -> &str {
        self
    }
}

impl Deref for Ty {
    type Target = str;

    fn deref(&self) -> &str {
        match self {
            Ty::Plain(ty) => ty,
            Ty::Shaped(ty) => ty,
        }
    }
}

impl AsRef<str> for Ty {
    fn as_ref(&self) -> &str {
        self
    }
}

impl From<&str> for Ty {
    fn from(ty: &str) -> Ty {
        let plain = [FLOAT, INT, BOOL, STR, COLOR, OBJECT, VOID, UNKNOWN, TYPELESS, UNCHECKED];
        match plain.into_iter().find(|&plain| plain == ty) {
            Some(plain) => Ty::Plain(plain),
            None => Ty::Shaped(ty.into()),
        }
    }
}

impl From<&String> for Ty {
    fn from(ty: &String) -> Ty {
        ty.as_str().into()
    }
}

impl From<String> for Ty {
    fn from(ty: String) -> Ty {
        ty.as_str().into()
    }
}

impl PartialEq<str> for Ty {
    fn eq(&self, other: &str) -> bool {
        **self == *other
    }
}

impl PartialEq<&str> for Ty {
    fn eq(&self, other: &&str) -> bool {
        **self == **other
    }
}
