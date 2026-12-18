// Bounded decoding of types that hold themselves. postcard recurses once per
// level with no limit of its own, so bytes that nest deeply enough would
// overflow the stack before any check of the decoded value could run.

use core::fmt;

use serde::de::{
    Deserialize, DeserializeSeed, Deserializer, EnumAccess, Error, MapAccess, SeqAccess,
    VariantAccess, Visitor,
};

/// Decode a `T` whose enums nest at most `LIMIT` deep, refusing the input at the
/// first one past it. Reads the bytes `T` itself does, so a field can name it in
/// `deserialize_with` and keep its blob form.
///
/// Only enums count, which is where the blob's types hold themselves. A struct
/// that holds itself through `Option<Box<Self>>` or `Vec<Self>` fields, with no
/// enum between, would nest uncounted.
pub(crate) fn decode_nested<'de, const LIMIT: usize, T, D>(input: D) -> Result<T, D::Error>
where
    T: Deserialize<'de>,
    D: Deserializer<'de>,
{
    T::deserialize(Nested {
        inner: input,
        left: LIMIT,
    })
}

// A serde half (deserializer, visitor, accessor or seed) carrying how many more
// enums may open inside it. Each hands the other halves on wrapped, so the count
// follows the recursion.
struct Nested<T> {
    inner: T,
    left: usize,
}

impl<T> Nested<T> {
    fn wrap<U>(&self, inner: U) -> Nested<U> {
        Nested {
            inner,
            left: self.left,
        }
    }
}

macro_rules! forward_deserialize {
    ($($method:ident($($arg:ident: $ty:ty),*);)+) => {$(
        fn $method<V: Visitor<'de>>(self, $($arg: $ty,)* visitor: V) -> Result<V::Value, D::Error> {
            let visitor = self.wrap(visitor);
            self.inner.$method($($arg,)* visitor)
        }
    )+};
}

impl<'de, D: Deserializer<'de>> Deserializer<'de> for Nested<D> {
    type Error = D::Error;

    forward_deserialize! {
        deserialize_any();
        deserialize_bool();
        deserialize_i8();
        deserialize_i16();
        deserialize_i32();
        deserialize_i64();
        deserialize_i128();
        deserialize_u8();
        deserialize_u16();
        deserialize_u32();
        deserialize_u64();
        deserialize_u128();
        deserialize_f32();
        deserialize_f64();
        deserialize_char();
        deserialize_str();
        deserialize_string();
        deserialize_bytes();
        deserialize_byte_buf();
        deserialize_option();
        deserialize_unit();
        deserialize_unit_struct(name: &'static str);
        deserialize_newtype_struct(name: &'static str);
        deserialize_seq();
        deserialize_tuple(len: usize);
        deserialize_tuple_struct(name: &'static str, len: usize);
        deserialize_map();
        deserialize_struct(name: &'static str, fields: &'static [&'static str]);
        deserialize_identifier();
        deserialize_ignored_any();
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        let Some(left) = self.left.checked_sub(1) else {
            return Err(D::Error::custom(format_args!("`{name}` nests too deeply")));
        };
        let visitor = Nested {
            inner: visitor,
            left,
        };
        self.inner.deserialize_enum(name, variants, visitor)
    }

    fn is_human_readable(&self) -> bool {
        self.inner.is_human_readable()
    }
}

macro_rules! forward_visit {
    ($($method:ident: $ty:ty;)+) => {$(
        fn $method<E: Error>(self, v: $ty) -> Result<V::Value, E> {
            self.inner.$method(v)
        }
    )+};
}

impl<'de, V: Visitor<'de>> Visitor<'de> for Nested<V> {
    type Value = V::Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.expecting(f)
    }

    forward_visit! {
        visit_bool: bool;
        visit_i8: i8;
        visit_i16: i16;
        visit_i32: i32;
        visit_i64: i64;
        visit_i128: i128;
        visit_u8: u8;
        visit_u16: u16;
        visit_u32: u32;
        visit_u64: u64;
        visit_u128: u128;
        visit_f32: f32;
        visit_f64: f64;
        visit_char: char;
        visit_str: &str;
        visit_borrowed_str: &'de str;
        visit_string: alloc::string::String;
        visit_bytes: &[u8];
        visit_borrowed_bytes: &'de [u8];
        visit_byte_buf: alloc::vec::Vec<u8>;
    }

    fn visit_none<E: Error>(self) -> Result<V::Value, E> {
        self.inner.visit_none()
    }

    fn visit_unit<E: Error>(self) -> Result<V::Value, E> {
        self.inner.visit_unit()
    }

    fn visit_some<D: Deserializer<'de>>(self, input: D) -> Result<V::Value, D::Error> {
        let input = self.wrap(input);
        self.inner.visit_some(input)
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(self, input: D) -> Result<V::Value, D::Error> {
        let input = self.wrap(input);
        self.inner.visit_newtype_struct(input)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<V::Value, A::Error> {
        let seq = self.wrap(seq);
        self.inner.visit_seq(seq)
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<V::Value, A::Error> {
        let map = self.wrap(map);
        self.inner.visit_map(map)
    }

    fn visit_enum<A: EnumAccess<'de>>(self, data: A) -> Result<V::Value, A::Error> {
        let data = self.wrap(data);
        self.inner.visit_enum(data)
    }
}

impl<'de, S: DeserializeSeed<'de>> DeserializeSeed<'de> for Nested<S> {
    type Value = S::Value;

    fn deserialize<D: Deserializer<'de>>(self, input: D) -> Result<S::Value, D::Error> {
        let input = self.wrap(input);
        self.inner.deserialize(input)
    }
}

impl<'de, A: SeqAccess<'de>> SeqAccess<'de> for Nested<A> {
    type Error = A::Error;

    fn next_element_seed<S: DeserializeSeed<'de>>(
        &mut self,
        seed: S,
    ) -> Result<Option<S::Value>, A::Error> {
        let seed = self.wrap(seed);
        self.inner.next_element_seed(seed)
    }

    fn size_hint(&self) -> Option<usize> {
        self.inner.size_hint()
    }
}

impl<'de, A: MapAccess<'de>> MapAccess<'de> for Nested<A> {
    type Error = A::Error;

    fn next_key_seed<S: DeserializeSeed<'de>>(
        &mut self,
        seed: S,
    ) -> Result<Option<S::Value>, A::Error> {
        let seed = self.wrap(seed);
        self.inner.next_key_seed(seed)
    }

    fn next_value_seed<S: DeserializeSeed<'de>>(&mut self, seed: S) -> Result<S::Value, A::Error> {
        let seed = self.wrap(seed);
        self.inner.next_value_seed(seed)
    }

    fn size_hint(&self) -> Option<usize> {
        self.inner.size_hint()
    }
}

impl<'de, A: EnumAccess<'de>> EnumAccess<'de> for Nested<A> {
    type Error = A::Error;
    type Variant = Nested<A::Variant>;

    fn variant_seed<S: DeserializeSeed<'de>>(
        self,
        seed: S,
    ) -> Result<(S::Value, Self::Variant), A::Error> {
        let left = self.left;
        let seed = self.wrap(seed);
        let (value, inner) = self.inner.variant_seed(seed)?;
        Ok((value, Nested { inner, left }))
    }
}

impl<'de, A: VariantAccess<'de>> VariantAccess<'de> for Nested<A> {
    type Error = A::Error;

    fn unit_variant(self) -> Result<(), A::Error> {
        self.inner.unit_variant()
    }

    fn newtype_variant_seed<S: DeserializeSeed<'de>>(self, seed: S) -> Result<S::Value, A::Error> {
        let seed = self.wrap(seed);
        self.inner.newtype_variant_seed(seed)
    }

    fn tuple_variant<V: Visitor<'de>>(self, len: usize, visitor: V) -> Result<V::Value, A::Error> {
        let visitor = self.wrap(visitor);
        self.inner.tuple_variant(len, visitor)
    }

    fn struct_variant<V: Visitor<'de>>(
        self,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, A::Error> {
        let visitor = self.wrap(visitor);
        self.inner.struct_variant(fields, visitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::boxed::Box;
    use alloc::string::ToString;
    use alloc::vec::Vec;
    use serde::{Deserialize, Serialize};

    // Holds itself through every shape a variant can.
    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    enum Tree {
        Leaf,
        Newtype(Box<Self>),
        Tuple(Box<Self>, Box<Self>),
        Struct { child: Option<Box<Self>> },
        List(Vec<Self>),
    }

    #[derive(Debug, PartialEq, Deserialize)]
    struct Holder(#[serde(deserialize_with = "decode_nested::<4, _, _>")] Tree);

    // `wraps` enums around a leaf, each opened by `wrap`.
    fn nest(wraps: usize, wrap: fn(Tree) -> Tree) -> Tree {
        (0..wraps).fold(Tree::Leaf, |inner, _| wrap(inner))
    }

    #[test]
    fn every_way_of_nesting_stops_at_the_limit() {
        let wraps: [fn(Tree) -> Tree; 4] = [
            |t| Tree::Newtype(Box::new(t)),
            |t| Tree::Tuple(Box::new(Tree::Leaf), Box::new(t)),
            |t| Tree::Struct {
                child: Some(Box::new(t)),
            },
            |t| Tree::List(alloc::vec![t]),
        ];
        for wrap in wraps {
            let at = nest(3, wrap);
            let bytes = postcard::to_allocvec(&at).expect("serialize");
            let json = serde_json::to_string(&at).expect("serialize");
            let held = Holder(at);
            assert_eq!(postcard::from_bytes::<Holder>(&bytes).as_ref(), Ok(&held));
            assert_eq!(
                serde_json::from_str::<Holder>(&json).expect("json at the limit"),
                held
            );

            let past = nest(4, wrap);
            let bytes = postcard::to_allocvec(&past).expect("serialize");
            let json = serde_json::to_string(&past).expect("serialize");
            assert!(postcard::from_bytes::<Holder>(&bytes).is_err(), "{past:?}");
            let err = serde_json::from_str::<Holder>(&json).expect_err("json past the limit");
            assert!(err.to_string().contains("`Tree` nests too deeply"), "{err}");
        }
    }

    // The limit is on depth alone: siblings do not add up.
    #[test]
    fn siblings_do_not_count_against_each_other() {
        let wide = Tree::List(
            (0..50)
                .map(|_| nest(2, |t| Tree::Newtype(Box::new(t))))
                .collect(),
        );
        let bytes = postcard::to_allocvec(&wide).expect("serialize");
        assert_eq!(postcard::from_bytes::<Holder>(&bytes), Ok(Holder(wide)));
    }
}
