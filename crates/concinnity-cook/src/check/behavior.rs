//! Semantic validation of Behavior args: declaration shape, name binding, and
//! expression types. Cross-asset name lookups (spawn templates, clips, scenes,
//! trigger volumes) are handled by the Behavior `CrossReferenced` impl.
//!
//! World variables take their type from the world's `Variables` asset. A world
//! that declares none keeps them implicit and integer-typed, so `check` is given
//! the declared table (empty when there is none) and `check_world` enforces that
//! a declared table accounts for every name a behavior uses.
//!
//! Every complaint carries where it was found (`check::fault`): the walk attaches
//! the hop it descended through as the error unwinds, so a caller holding the
//! authored JSON can address the value at fault. A build reports the message
//! alone, which is why the string-returning entry points are unchanged.

use crate::world_builder::Diagnostic;
use serde_json::Value;

use concinnity_engine::components::{Behavior, InputKey, SceneTransition};

use crate::authoring::registry::{RegisteredType, ScopeResolution};
use crate::check::fault::{Fault, Locate, Step, field};

// What an expression produces. Entity values are opaque handles: they compare
// for identity and feed entity-taking expressions, and nothing else.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ty {
    Bool,
    Int,
    Float,
    Vec3,
    Entity,
}

impl Ty {
    fn name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Int => "int",
            Self::Float => "float",
            Self::Vec3 => "vec3",
            Self::Entity => "entity",
        }
    }

    fn is_numeric(self) -> bool {
        matches!(self, Self::Int | Self::Float | Self::Vec3)
    }

    // Only scalars have an ordering; comparing vectors or entities with `lt`
    // and friends is a type error rather than a component-wise operation.
    fn is_ordered(self) -> bool {
        matches!(self, Self::Int | Self::Float)
    }
}

// The world's declared variables, by name. Empty when the world declares no
// `Variables` asset, which leaves every variable implicit and integer-typed.
#[derive(Default)]
pub(crate) struct DeclaredVars {
    declared: bool,
    types: Vec<(String, Ty)>,
}

impl DeclaredVars {
    // Whether the world declares a `Variables` table; without one every
    // variable is implicit and an integer.
    pub(crate) fn is_declared(&self) -> bool {
        self.declared
    }

    // The type of the declared variable `name` ("bool", "int", "float",
    // "vec3"), or `None` when the table declares no such variable.
    pub(crate) fn type_name(&self, name: &str) -> Option<&'static str> {
        self.types
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, ty)| ty.name())
    }

    // Read the world's `Variables` asset args. Malformed entries are skipped;
    // the asset's own check reports them.
    pub(crate) fn from_args(args: &Value) -> Self {
        Self {
            declared: true,
            types: array(args, "vars")
                .iter()
                .filter_map(|d| {
                    let name = d.get("name")?.as_str()?;
                    Some((name.to_string(), d.get("value").and_then(literal_ty)?))
                })
                .collect(),
        }
    }

    fn ty(&self, name: &str) -> Option<Ty> {
        self.types
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, t)| *t)
            // Undeclared variables are integers unless a table is authoritative.
            .or(if self.declared { None } else { Some(Ty::Int) })
    }
}

// A name bound in a behavior body.
struct Binding<'a> {
    name: &'a str,
    ty: Ty,
    // The undeclared variable its value takes its int type from, if any.
    undeclared: Option<&'a str>,
}

impl<'a> Binding<'a> {
    fn entity(name: &'a str) -> Self {
        Self {
            name,
            ty: Ty::Entity,
            undeclared: None,
        }
    }
}

// Names visible while checking one behavior body.
struct Scope<'a> {
    entity_scoped: bool,
    locals: Vec<(&'a str, Ty)>,
    queries: Vec<&'a str>,
    // `let`, `for_each`, and `spawn` bindings, innermost last.
    bindings: Vec<Binding<'a>>,
    vars: &'a DeclaredVars,
    // Nodes and expressions open around the one being checked.
    depth: usize,
    // The check stopped at one nested past the limit.
    too_deep: bool,
}

impl<'a> Scope<'a> {
    // Open one more node or expression, or fail at the nesting limit. `body`
    // words the complaint, so the labels added on the way out do not pile up.
    fn enter(&mut self) -> Result<(), Fault> {
        if self.depth >= Behavior::MAX_DEPTH {
            self.too_deep = true;
            return Err(Fault::new("nests too deeply"));
        }
        self.depth += 1;
        Ok(())
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }

    fn local(&self, name: &str) -> Option<Ty> {
        self.locals
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, t)| *t)
    }

    fn binding(&self, name: &str) -> Option<&Binding<'a>> {
        self.bindings.iter().rev().find(|b| b.name == name)
    }

    fn has_query(&self, name: &str) -> bool {
        self.queries.contains(&name)
    }
}

pub(crate) fn check(name: &str, args: &Value) -> Result<(), Diagnostic> {
    check_with_vars(name, args, &DeclaredVars::default())
}

/// Validate one behavior's args against the world's declared variables, for
/// callers holding a single asset rather than an expanded world (the editor's
/// Behavior panel). `variables` is the world `Variables` asset's args, or
/// `None` when the world declares none, which leaves every variable implicit
/// and integer-typed. Cross-asset name resolution is not covered here; that is
/// the `CrossReferenced` pass over the whole world.
///
/// The [Fault] says where in `args` the problem is,
/// for callers that can show the author the spot; its `message` is the same text
/// a build reports.
///
/// # Errors
///
/// Returns a [`Fault`] if the behavior's args do not check against the declared
/// variables.
pub fn check_with_variables(
    name: &str,
    args: &Value,
    variables: Option<&Value>,
) -> Result<(), Fault> {
    let declared = variables.map_or_default(DeclaredVars::from_args);
    // Every complaint reads "Behavior '<name>': ...", so the label is attached
    // once here rather than at each return in `body`.
    body(args, &declared).map_err(|f| f.about(&format!("Behavior '{name}':")))
}

/// Validate the world's `Variables` asset: every declaration needs a name and a
/// typed starting value, and no name may repeat. For callers holding the asset
/// alone rather than an expanded world (the editor's Variables panel).
///
/// # Errors
///
/// Returns an error if a declaration has no name, repeats a name, or lacks a
/// typed starting value.
pub fn check_variables(name: &str, args: &Value) -> Result<(), Diagnostic> {
    let err = |detail: String| Diagnostic::asset("Variables", name, detail);
    let mut seen: Vec<&str> = Vec::new();
    for (i, decl) in array(args, "vars").iter().enumerate() {
        let var = decl.get("name").and_then(|v| v.as_str()).unwrap_or("");
        if var.is_empty() {
            return Err(err(format!("variable #{i} has no `name`")));
        }
        if seen.contains(&var) {
            return Err(err(format!("duplicate variable '{var}'")));
        }
        seen.push(var);
        if decl.get("value").and_then(literal_ty).is_none() {
            return Err(err(format!(
                "variable '{var}' needs a typed `value` (bool, int, float, or vec3)"
            )));
        }
    }
    Ok(())
}

// Whether a behavior can match entities by this component name, and if not, why.
// Only types that survive into the running world can be matched.
fn unmatchable(component: &str) -> Option<String> {
    let Some(ty) = RegisteredType::parse(component) else {
        return Some(format!("unknown component '{component}'"));
    };
    match ty.scope_resolution() {
        ScopeResolution::Column(_) => None,
        ScopeResolution::Consumed => Some(format!(
            "'{component}', which is consumed when the world starts and matches \
             nothing from the first tick; name the runtime components it \
             decomposes into instead"
        )),
        ScopeResolution::Expanded => Some(format!(
            "'{component}', which the build expands into the components it \
             stands for, so no entity ever carries it"
        )),
        ScopeResolution::Resource => Some(format!(
            "'{component}', which is a resource reached by handle rather than a \
             component column"
        )),
    }
}

pub(crate) fn check_with_vars(
    name: &str,
    args: &Value,
    vars: &DeclaredVars,
) -> Result<(), Diagnostic> {
    body(args, vars).map_err(|f| Diagnostic::asset("Behavior", name, f.message))
}

fn body(args: &Value, vars: &DeclaredVars) -> Result<(), Fault> {
    let scope_names = str_array(args, "scope");
    for component in &scope_names {
        if let Some(why) = unmatchable(component) {
            return Err(Fault::new(format!("`scope` names {why}")).within(field("scope")));
        }
    }
    let entity_scoped = !scope_names.is_empty();

    let mut locals: Vec<(&str, Ty)> = Vec::new();
    for (i, decl) in array(args, "locals").iter().enumerate() {
        let at = |f: Fault| f.within(Step::Index(i)).within(field("locals"));
        let local_name = decl.get("name").and_then(|v| v.as_str()).unwrap_or("");
        if local_name.is_empty() {
            return Err(at(Fault::new(format!("local #{i} has no `name`"))));
        }
        if locals.iter().any(|(n, _)| *n == local_name) {
            return Err(at(Fault::new(format!("duplicate local '{local_name}'"))));
        }
        let Some(ty) = decl.get("value").and_then(literal_ty) else {
            return Err(at(Fault::new(format!(
                "local '{local_name}' needs a typed `value` (bool, int, float, or vec3)"
            ))
            .within(field("value"))));
        };
        locals.push((local_name, ty));
    }
    if !entity_scoped && !locals.is_empty() {
        return Err(Fault::new(
            "`locals` need a `scope`: a world-scoped behavior has no entity to hold them; name \
             a component of the entity that keeps them in `scope`, or keep the values in the \
             world's Variables",
        )
        .within(field("locals")));
    }

    let mut queries: Vec<&str> = Vec::new();
    for (i, decl) in array(args, "queries").iter().enumerate() {
        let at = |f: Fault| f.within(Step::Index(i)).within(field("queries"));
        let query_name = decl.get("name").and_then(|v| v.as_str()).unwrap_or("");
        if query_name.is_empty() {
            return Err(at(Fault::new(format!("query #{i} has no `name`"))));
        }
        if queries.contains(&query_name) {
            return Err(at(Fault::new(format!("duplicate query '{query_name}'"))));
        }
        let has = str_array(decl, "has");
        if has.is_empty() {
            return Err(at(Fault::new(format!(
                "query '{query_name}' needs at least one component in `has`"
            ))
            .within(field("has"))));
        }
        for component in &has {
            if let Some(why) = unmatchable(component) {
                return Err(at(
                    Fault::new(format!("query '{query_name}' names {why}")).within(field("has"))
                ));
            }
        }
        queries.push(query_name);
    }

    // A variable source must name a variable that exists.
    if let Some(watched) = args.get("on").and_then(|v| v.get("variable")) {
        let watched = watched.as_str().unwrap_or("");
        if watched.is_empty() || vars.ty(watched).is_none() {
            return Err(Fault::new(format!(
                "`variable` source watches undeclared variable '{watched}'; add it to the \
                 world's Variables"
            ))
            .within(field("variable"))
            .within(field("on")));
        }
    }

    if args.get("on").and_then(Value::as_str) == Some("spawned") && !entity_scoped {
        return Err(Fault::new(
            "`spawned` source needs a `scope`: it fires on the entity that spawned",
        )
        .within(field("on")));
    }

    let mut scope = Scope {
        entity_scoped,
        locals,
        queries,
        bindings: Vec::new(),
        vars,
        depth: 0,
        too_deep: false,
    };
    let mut checked = check_nodes(args.get("do"), &mut scope).at_field("do");
    if scope.too_deep
        && let Err(fault) = &mut checked
    {
        fault.message = format!(
            "nodes and expressions nest more than {} levels deep; bind the inner parts of an \
             expression with `let`, or split the behavior",
            Behavior::MAX_DEPTH
        );
    }
    checked
}

fn check_nodes<'a>(nodes: Option<&'a Value>, scope: &mut Scope<'a>) -> Result<(), Fault> {
    let nodes = nodes.and_then(|v| v.as_array()).map(Vec::as_slice);
    let depth = scope.bindings.len();
    for (i, node) in nodes.unwrap_or(&[]).iter().enumerate() {
        check_node(node, scope).at_index(i)?;
    }
    // Bindings introduced by this list fall out of scope with it.
    scope.bindings.truncate(depth);
    Ok(())
}

fn check_node<'a>(node: &'a Value, scope: &mut Scope<'a>) -> Result<(), Fault> {
    let Some((verb, body)) = single_key(node) else {
        return Err(Fault::new("a node must be a single-key object"));
    };
    // A node's settings live under its verb, so that key is the hop into it.
    // An unrecognized verb is located under itself too, which addresses nothing
    // in particular -- resolving a location falls back to the nearest place that
    // does, which is the node.
    scope.enter()?;
    let checked = check_verb(verb, body, scope).at_field(verb);
    scope.leave();
    checked
}

fn check_verb<'a>(verb: &str, body: &'a Value, scope: &mut Scope<'a>) -> Result<(), Fault> {
    match verb {
        "if" => {
            expect(body.get("cond"), Ty::Bool, "`if` condition", scope).at_field("cond")?;
            check_nodes(body.get("then"), scope).at_field("then")?;
            check_nodes(body.get("else"), scope).at_field("else")?;
        }
        "for_each" => {
            let query = body.get("query").and_then(|v| v.as_str()).unwrap_or("");
            if !scope.has_query(query) {
                return Err(
                    Fault::new(format!("`for_each` names undeclared query '{query}'"))
                        .within(field("query")),
                );
            }
            let bind = body.get("bind").and_then(|v| v.as_str()).unwrap_or("");
            if bind.is_empty() {
                return Err(Fault::new("`for_each` requires a `bind` name").within(field("bind")));
            }
            let depth = scope.bindings.len();
            scope.bindings.push(Binding::entity(bind));
            check_nodes(body.get("do"), scope).at_field("do")?;
            scope.bindings.truncate(depth);
        }
        "after" => {
            expect(body.get("seconds"), Ty::Float, "`after` seconds", scope).at_field("seconds")?;
            // The block runs on the bindings live where the node sits, so it
            // checks in this scope; anything it binds still falls out with it,
            // exactly as `check_nodes` does for every other list.
            check_nodes(body.get("do"), scope).at_field("do")?;
        }
        "let" => {
            let bind = body.get("name").and_then(|v| v.as_str()).unwrap_or("");
            if bind.is_empty() {
                return Err(Fault::new("`let` requires a `name`").within(field("name")));
            }
            let ty = expr_ty(body.get("value"), scope)
                .map_err(|f| f.about("`let`"))
                .at_field("value")?;
            let undeclared = body
                .get("value")
                .filter(|_| ty == Ty::Int)
                .and_then(|value| undeclared_in(value, scope));
            scope.bindings.push(Binding {
                name: bind,
                ty,
                undeclared,
            });
        }
        "set" => {
            let var = body.get("var").and_then(|v| v.as_str()).unwrap_or("");
            if var.is_empty() {
                return Err(Fault::new("`set` requires a variable `var`").within(field("var")));
            }
            let Some(ty) = scope.vars.ty(var) else {
                return Err(Fault::new(format!(
                    "`set` writes undeclared variable '{var}'; add it to the world's Variables"
                ))
                .within(field("var")));
            };
            let hint = if scope.vars.is_declared() {
                String::new()
            } else {
                undeclared_hint(var)
            };
            expect_or(body.get("value"), ty, "`set` value", &hint, scope).at_field("value")?;
        }
        "set_local" => {
            let local = body.get("local").and_then(|v| v.as_str()).unwrap_or("");
            let Some(ty) = scope.local(local) else {
                return Err(
                    Fault::new(format!("`set_local` names undeclared local '{local}'"))
                        .within(field("local")),
                );
            };
            expect(body.get("value"), ty, "`set_local` value", scope).at_field("value")?;
        }
        "set_transform" => {
            expect(
                body.get("entity"),
                Ty::Entity,
                "`set_transform` entity",
                scope,
            )
            .at_field("entity")?;
            for part in ["position", "rotation_deg", "scale"] {
                if body.get(part).is_some_and(|v| !v.is_null()) {
                    expect(
                        body.get(part),
                        Ty::Vec3,
                        &format!("`set_transform` {part}"),
                        scope,
                    )
                    .at_field(part)?;
                }
            }
        }
        "spawn" => {
            if let Some(bind) = body.get("bind").and_then(|v| v.as_str()) {
                if bind.is_empty() {
                    return Err(Fault::new("`spawn` `bind` cannot be empty").within(field("bind")));
                }
                scope.bindings.push(Binding::entity(bind));
            }
        }
        "despawn" | "show" | "hide" | "wake" => {
            expect(
                body.get("target"),
                Ty::Entity,
                &format!("`{verb}` target"),
                scope,
            )
            .at_field("target")?;
        }
        "reparent" => {
            expect(body.get("child"), Ty::Entity, "`reparent` child", scope).at_field("child")?;
            if body.get("parent").is_some_and(|v| !v.is_null()) {
                expect(body.get("parent"), Ty::Entity, "`reparent` parent", scope)
                    .at_field("parent")?;
            }
        }
        "scene" => {
            // The node's transition is typed, so the bake would refuse an
            // unknown name; named here, the world hears which node and what it
            // could have written instead.
            if let Some(name) = body.get("transition").and_then(|v| v.as_str())
                && SceneTransition::from_str_norm(name).is_none()
            {
                return Err(Fault::new(format!(
                    "unknown `scene` transition '{name}' (expected one of {})",
                    SceneTransition::NAMES.join(" | ")
                ))
                .within(field("transition")));
            }
        }
        "sound" | "screen" | "story" | "save" => {}
        other => return Err(Fault::new(format!("unknown node `{other}`"))),
    }
    Ok(())
}

// Check an expression against an expected type.
fn expect(expr: Option<&Value>, want: Ty, what: &str, scope: &mut Scope<'_>) -> Result<(), Fault> {
    expect_or(expr, want, what, "", scope)
}

// `expect`, with `hint` ending the complaint about a type that does not match.
fn expect_or(
    expr: Option<&Value>,
    want: Ty,
    what: &str,
    hint: &str,
    scope: &mut Scope<'_>,
) -> Result<(), Fault> {
    let got = expr_ty(expr, scope).map_err(|f| f.about(what))?;
    if got != want {
        return Err(Fault::new(format!(
            "{what} must be {}, found {}{hint}{}",
            want.name(),
            got.name(),
            int_hint(&[(expr, got)], scope)
        )));
    }
    Ok(())
}

// The undeclared variable the int `expr` gets its type from, if any. `expr`
// has passed its own check, so it nests no deeper than one may.
fn undeclared_in<'v>(expr: &'v Value, scope: &Scope<'v>) -> Option<&'v str> {
    let (verb, body) = single_key(expr)?;
    match verb {
        "var" if !scope.vars.is_declared() => body.as_str(),
        "bind" => scope.binding(body.as_str()?)?.undeclared,
        "abs" => undeclared_in(body, scope),
        "add" | "sub" | "mul" | "div" | "min" | "max" => body
            .as_array()?
            .iter()
            .find_map(|part| undeclared_in(part, scope)),
        _ => None,
    }
}

// What a complaint about the types of `operands` ends with when one of them is
// an int only because a variable is not declared; empty otherwise.
fn int_hint(operands: &[(Option<&Value>, Ty)], scope: &Scope<'_>) -> String {
    operands
        .iter()
        .filter(|(_, ty)| *ty == Ty::Int)
        .find_map(|(expr, _)| undeclared_in((*expr)?, scope))
        .map_or_default(undeclared_hint)
}

fn undeclared_hint(var: &str) -> String {
    format!(
        "; variable '{var}' is not declared here, so it counts as an int: declare it in a \
         Variables asset with a value of the type it holds"
    )
}

// A point operand: a vector, or an entity whose position stands in for one.
// Every spatial expression takes its point this way, so `self` and a literal
// vector both read.
fn expect_point(expr: Option<&Value>, what: &str, scope: &mut Scope<'_>) -> Result<(), Fault> {
    let got = expr_ty(expr, scope).map_err(|f| f.about(what))?;
    if got != Ty::Vec3 && got != Ty::Entity {
        return Err(Fault::new(format!(
            "{what} must be vec3 or entity, found {}{}",
            got.name(),
            int_hint(&[(expr, got)], scope)
        )));
    }
    Ok(())
}

fn expr_ty(expr: Option<&Value>, scope: &mut Scope<'_>) -> Result<Ty, Fault> {
    let Some(expr) = expr else {
        return Err(Fault::new("is missing"));
    };
    scope.enter()?;
    let ty = present_expr_ty(expr, scope);
    scope.leave();
    ty
}

fn present_expr_ty(expr: &Value, scope: &mut Scope<'_>) -> Result<Ty, Fault> {
    // Unit variants serialize as bare strings.
    if let Some(word) = expr.as_str() {
        return match word {
            "self" if scope.entity_scoped => Ok(Ty::Entity),
            "self" => Err(Fault::new(
                "`self` needs a `scope`: a world-scoped behavior has no entity",
            )),
            "dt" | "elapsed" => Ok(Ty::Float),
            other => Err(Fault::new(format!("names unknown expression `{other}`"))),
        };
    }
    let Some((verb, body)) = single_key(expr) else {
        return Err(Fault::new(
            "must be a single-key object or one of `self`, `dt`, `elapsed`",
        ));
    };
    match verb {
        "bool" => Ok(Ty::Bool),
        "int" => Ok(Ty::Int),
        "float" => Ok(Ty::Float),
        "vec3" => Ok(Ty::Vec3),
        "var" => match body.as_str().unwrap_or("") {
            "" => Err(Fault::new("`var` requires a variable name")),
            var => scope.vars.ty(var).ok_or_else(|| {
                Fault::new(format!(
                    "reads undeclared variable '{var}'; add it to the world's Variables"
                ))
            }),
        },
        "local" => {
            let local = body.as_str().unwrap_or("");
            scope
                .local(local)
                .ok_or_else(|| Fault::new(format!("reads undeclared local '{local}'")))
        }
        "bind" => {
            let bind = body.as_str().unwrap_or("");
            scope
                .binding(bind)
                .map(|b| b.ty)
                .ok_or_else(|| Fault::new(format!("reads unbound name '{bind}'")))
        }
        // Resolution of the asset name itself is a cross-reference check.
        "named" => Ok(Ty::Entity),
        "position" => {
            expect(Some(body), Ty::Entity, "`position` operand", scope)?;
            Ok(Ty::Vec3)
        }
        "alive" => {
            expect(Some(body), Ty::Entity, "`alive` operand", scope)?;
            Ok(Ty::Bool)
        }
        "distance" => {
            let (a, b) = pair(body, "distance")?;
            expect(Some(a), Ty::Entity, "`distance` operand", scope)?;
            expect(Some(b), Ty::Entity, "`distance` operand", scope)?;
            Ok(Ty::Float)
        }
        "first" | "count" => {
            let query = body.as_str().unwrap_or("");
            if !scope.has_query(query) {
                return Err(Fault::new(format!(
                    "`{verb}` names undeclared query '{query}'"
                )));
            }
            Ok(if verb == "first" { Ty::Entity } else { Ty::Int })
        }
        "nearest" | "count_within" | "raycast" => {
            let query = body.get("query").and_then(|v| v.as_str()).unwrap_or("");
            if !scope.has_query(query) {
                return Err(
                    Fault::new(format!("`{verb}` names undeclared query '{query}'"))
                        .within(field("query")),
                );
            }
            match verb {
                "nearest" => {
                    expect_point(body.get("of"), "`nearest` point", scope).at_field("of")?;
                    Ok(Ty::Entity)
                }
                "count_within" => {
                    expect_point(body.get("of"), "`count_within` point", scope).at_field("of")?;
                    expect(
                        body.get("radius"),
                        Ty::Float,
                        "`count_within` radius",
                        scope,
                    )
                    .at_field("radius")?;
                    Ok(Ty::Int)
                }
                _ => {
                    expect_point(body.get("from"), "`raycast` origin", scope).at_field("from")?;
                    expect(body.get("dir"), Ty::Vec3, "`raycast` direction", scope)
                        .at_field("dir")?;
                    expect(body.get("distance"), Ty::Float, "`raycast` distance", scope)
                        .at_field("distance")?;
                    Ok(Ty::Entity)
                }
            }
        }
        "normalize" => {
            expect(Some(body), Ty::Vec3, "`normalize` operand", scope)?;
            Ok(Ty::Vec3)
        }
        "held" => match serde_json::from_value::<InputKey>(body.clone()) {
            Ok(_) => Ok(Ty::Bool),
            Err(_) => Err(Fault::new(format!(
                "`held` names unknown key {body}; see InputKey for the key names"
            ))),
        },
        "x" | "y" | "z" => {
            expect(Some(body), Ty::Vec3, &format!("`{verb}` operand"), scope)?;
            Ok(Ty::Float)
        }
        "vec" => {
            let parts = body
                .as_array()
                .filter(|parts| parts.len() == 3)
                .ok_or_else(|| Fault::new("`vec` takes exactly three numbers"))?;
            for part in parts {
                expect(Some(part), Ty::Float, "`vec` component", scope)?;
            }
            Ok(Ty::Vec3)
        }
        "abs" => {
            let ty = expr_ty(Some(body), scope).map_err(|f| f.about("`abs` operand"))?;
            if !ty.is_numeric() {
                return Err(Fault::new(format!(
                    "`abs` needs a number, found {}",
                    ty.name()
                )));
            }
            Ok(ty)
        }
        "not" => {
            expect(Some(body), Ty::Bool, "`not` operand", scope)?;
            Ok(Ty::Bool)
        }
        "all" | "any" => {
            let items = body
                .as_array()
                .ok_or_else(|| Fault::new(format!("`{verb}` takes a list of conditions")))?;
            for item in items {
                expect(Some(item), Ty::Bool, &format!("`{verb}` operand"), scope)?;
            }
            Ok(Ty::Bool)
        }
        "add" | "sub" | "mul" | "div" | "min" | "max" => {
            let (a, b) = pair(body, verb)?;
            let lhs = expr_ty(Some(a), scope)?;
            let rhs = expr_ty(Some(b), scope)?;
            if !lhs.is_numeric() || !rhs.is_numeric() {
                return Err(Fault::new(format!(
                    "`{verb}` needs numbers, found {} and {}{}",
                    lhs.name(),
                    rhs.name(),
                    int_hint(&[(Some(a), lhs), (Some(b), rhs)], scope)
                )));
            }
            // Scaling a vector by a scalar is the one mixed form allowed, and
            // only for the operators where it means something.
            match (lhs, rhs) {
                (a, b) if a == b => Ok(a),
                (Ty::Vec3, Ty::Float) if verb == "mul" || verb == "div" => Ok(Ty::Vec3),
                (Ty::Float, Ty::Vec3) if verb == "mul" => Ok(Ty::Vec3),
                _ => Err(Fault::new(format!(
                    "`{verb}` cannot mix {} and {}{}",
                    lhs.name(),
                    rhs.name(),
                    int_hint(&[(Some(a), lhs), (Some(b), rhs)], scope)
                ))),
            }
        }
        "eq" | "ne" => {
            let (a, b) = pair(body, verb)?;
            let lhs = expr_ty(Some(a), scope)?;
            let rhs = expr_ty(Some(b), scope)?;
            if lhs != rhs {
                return Err(Fault::new(format!(
                    "`{verb}` cannot compare {} with {}{}",
                    lhs.name(),
                    rhs.name(),
                    int_hint(&[(Some(a), lhs), (Some(b), rhs)], scope)
                )));
            }
            Ok(Ty::Bool)
        }
        "lt" | "le" | "gt" | "ge" => {
            let (a, b) = pair(body, verb)?;
            let lhs = expr_ty(Some(a), scope)?;
            let rhs = expr_ty(Some(b), scope)?;
            if lhs != rhs || !lhs.is_ordered() {
                return Err(Fault::new(format!(
                    "`{verb}` needs two ints or two floats, found {} and {}{}",
                    lhs.name(),
                    rhs.name(),
                    int_hint(&[(Some(a), lhs), (Some(b), rhs)], scope)
                )));
            }
            Ok(Ty::Bool)
        }
        other => Err(Fault::new(format!("names unknown expression `{other}`"))),
    }
}

fn literal_ty(value: &Value) -> Option<Ty> {
    match single_key(value)?.0 {
        "bool" => Some(Ty::Bool),
        "int" => Some(Ty::Int),
        "float" => Some(Ty::Float),
        "vec3" => Some(Ty::Vec3),
        _ => None,
    }
}

fn pair<'a>(body: &'a Value, verb: &str) -> Result<(&'a Value, &'a Value), Fault> {
    match body.as_array() {
        Some(items) if items.len() == 2 => Ok((&items[0], &items[1])),
        _ => Err(Fault::new(format!("`{verb}` takes exactly two operands"))),
    }
}

fn single_key(value: &Value) -> Option<(&str, &Value)> {
    let map = value.as_object()?;
    if map.len() != 1 {
        return None;
    }
    map.iter().next().map(|(k, v)| (k.as_str(), v))
}

fn array<'a>(args: &'a Value, key: &str) -> &'a [Value] {
    args.get(key)
        .and_then(|v| v.as_array())
        .map_or_default(Vec::as_slice)
}

fn str_array<'a>(args: &'a Value, key: &str) -> Vec<&'a str> {
    array(args, key).iter().filter_map(|v| v.as_str()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_json(json: &str) -> Result<(), String> {
        check("b", &serde_json::from_str(json).expect("args parse")).map_err(|e| e.to_string())
    }

    fn expect_err(json: &str, needle: &str) {
        let e = check_json(json).expect_err("expected a validation error");
        assert!(
            e.contains(needle),
            "error {e:?} does not mention {needle:?}"
        );
    }

    // Where a complaint points, for the callers that can show the author the
    // spot rather than only the sentence.
    fn fault_at(json: &str) -> Vec<Step> {
        check_with_variables("b", &serde_json::from_str(json).expect("args parse"), None)
            .expect_err("expected a validation error")
            .at
    }

    fn at(steps: &[&str]) -> Vec<Step> {
        steps
            .iter()
            .map(|s| match s.parse::<usize>() {
                Ok(i) => Step::Index(i),
                Err(_) => field(s),
            })
            .collect()
    }

    // One node, then `levels - 1` levels of nested `not` ending in a literal.
    fn nested_not(levels: usize) -> String {
        let nots = levels - 2;
        format!(
            r#"{{"do":[{{"if":{{"cond":{}{{"bool":true}}{}}}}}]}}"#,
            r#"{"not":"#.repeat(nots),
            "}".repeat(nots)
        )
    }

    // `levels` nested `if` nodes, the last one's condition a level of its own.
    fn nested_if(levels: usize) -> String {
        let ifs = levels - 1;
        format!(
            r#"{{"do":[{}{}]}}"#,
            r#"{"if":{"cond":{"bool":true},"then":["#.repeat(ifs),
            "]}}".repeat(ifs)
        )
    }

    // Each shape at the limit passes and is text a parser reads; one level more
    // is refused in a sentence of its own, whatever it is nested in.
    #[test]
    fn nesting_past_the_limit_is_rejected() {
        for shape in [nested_not, nested_if] {
            check_json(&shape(Behavior::MAX_DEPTH)).expect("the limit itself is allowed");
            let err = check_json(&shape(Behavior::MAX_DEPTH + 1)).expect_err("past the limit");
            assert!(
                err.contains("'b'") && err.contains("nest more than 32 levels deep"),
                "{err}"
            );
            assert!(!err.contains("operand"), "{err}");
        }
    }

    #[test]
    fn empty_behavior_passes() {
        check_json("{}").expect("empty behavior is valid");
    }

    // A misspelled transition used to bake and then cut at run time; it is a
    // named complaint now, pointing at the field that holds it.
    #[test]
    fn an_unknown_scene_transition_is_rejected_by_name() {
        expect_err(
            r#"{"do":[{"scene":{"scene":"hub","transition":"fade"}}]}"#,
            "unknown `scene` transition 'fade'",
        );
        assert_eq!(
            fault_at(r#"{"do":[{"scene":{"scene":"hub","transition":"fade"}}]}"#),
            at(&["do", "0", "scene", "transition"])
        );
        for name in SceneTransition::NAMES {
            check_json(&format!(
                r#"{{"do":[{{"scene":{{"scene":"hub","transition":"{name}"}}}}]}}"#
            ))
            .unwrap_or_else(|e| panic!("{name} is a transition the check refuses: {e}"));
        }
    }

    #[test]
    fn world_scoped_set_passes() {
        check_json(r#"{"on":"start","do":[{"set":{"var":"visits","value":{"int":1}}}]}"#)
            .expect("world-scoped set is valid");
    }

    #[test]
    fn unknown_scope_component_is_rejected() {
        expect_err(r#"{"scope":["Nonesuch"]}"#, "unknown component 'Nonesuch'");
    }

    #[test]
    fn unknown_query_component_is_rejected() {
        expect_err(
            r#"{"queries":[{"name":"q","has":["Nonesuch"]}]}"#,
            "unknown component 'Nonesuch'",
        );
    }

    // A name a running world can never carry is worse than an unknown one: it
    // parses, so nothing complained, and the behavior simply never fired.
    #[test]
    fn a_consumed_scope_component_is_rejected() {
        expect_err(r#"{"scope":["Screen"]}"#, "consumed when the world starts");
    }

    #[test]
    fn a_build_only_scope_component_is_rejected() {
        expect_err(r#"{"scope":["Prefab"]}"#, "expands into the components it");
    }

    #[test]
    fn a_resource_scope_component_is_rejected() {
        expect_err(r#"{"scope":["Material"]}"#, "reached by handle");
    }

    #[test]
    fn a_consumed_query_component_is_rejected() {
        expect_err(
            r#"{"queries":[{"name":"q","has":["Screen"]}]}"#,
            "consumed when the world starts",
        );
    }

    // Prop is drained at start like the rest, but decomposition leaves a marker
    // behind, so scoping to it stays valid and is the ordinary way to write a
    // per-prop behavior.
    #[test]
    fn scoping_to_prop_passes() {
        check_json(r#"{"on":"tick","scope":["Prop"],"do":[]}"#).expect("Prop is scopable");
        check_json(r#"{"queries":[{"name":"q","has":["Prop"]}]}"#).expect("Prop is queryable");
    }

    #[test]
    fn locals_need_a_scope() {
        expect_err(
            r#"{"locals":[{"name":"speed","value":{"float":1.0}}]}"#,
            "name a component of the entity that keeps them in `scope`",
        );
    }

    #[test]
    fn duplicate_local_is_rejected() {
        expect_err(
            r#"{"scope":["Prop"],"locals":[{"name":"a","value":{"int":0}},{"name":"a","value":{"int":1}}]}"#,
            "duplicate local 'a'",
        );
    }

    #[test]
    fn self_needs_a_scope() {
        expect_err(
            r#"{"do":[{"despawn":{"target":"self"}}]}"#,
            "`self` needs a `scope`",
        );
    }

    #[test]
    fn spawned_source_needs_a_scope() {
        expect_err(r#"{"on":"spawned"}"#, "`spawned` source needs a `scope`");
    }

    #[test]
    fn undeclared_query_is_rejected() {
        expect_err(
            r#"{"do":[{"for_each":{"query":"ghosts","bind":"e","do":[]}}]}"#,
            "undeclared query 'ghosts'",
        );
    }

    #[test]
    fn unbound_name_is_rejected() {
        expect_err(
            r#"{"do":[{"despawn":{"target":{"bind":"nope"}}}]}"#,
            "unbound name 'nope'",
        );
    }

    #[test]
    fn binding_falls_out_of_scope_after_its_list() {
        expect_err(
            r#"{"queries":[{"name":"q","has":["Prop"]}],
                "do":[{"for_each":{"query":"q","bind":"e","do":[]}},
                      {"despawn":{"target":{"bind":"e"}}}]}"#,
            "unbound name 'e'",
        );
    }

    #[test]
    fn spawn_binding_is_usable_afterwards() {
        check_json(r#"{"do":[{"spawn":{"bind":"made"}},{"despawn":{"target":{"bind":"made"}}}]}"#)
            .expect("a spawn binding is usable later in the same list");
    }

    #[test]
    fn type_mismatch_in_distance_is_rejected() {
        expect_err(
            r#"{"scope":["Prop"],"do":[{"let":{"name":"d","value":{"distance":["self",{"float":3.0}]}}}]}"#,
            "must be entity, found float",
        );
    }

    #[test]
    fn mixing_vec3_and_float_in_add_is_rejected() {
        expect_err(
            r#"{"do":[{"let":{"name":"x","value":{"add":[{"vec3":[0,0,0]},{"float":1.0}]}}}]}"#,
            "cannot mix vec3 and float",
        );
    }

    #[test]
    fn scaling_a_vector_by_a_scalar_is_allowed() {
        check_json(
            r#"{"do":[{"let":{"name":"x","value":{"mul":[{"vec3":[0,1,0]},{"float":2.0}]}}}]}"#,
        )
        .expect("vec3 * float scales");
    }

    #[test]
    fn ordering_a_vector_is_rejected() {
        expect_err(
            r#"{"do":[{"if":{"cond":{"lt":[{"vec3":[0,0,0]},{"vec3":[1,1,1]}]}}}]}"#,
            "needs two ints or two floats",
        );
    }

    #[test]
    fn set_local_type_must_match_declaration() {
        expect_err(
            r#"{"scope":["Prop"],"locals":[{"name":"speed","value":{"float":1.0}}],
                "do":[{"set_local":{"local":"speed","value":{"int":2}}}]}"#,
            "must be float, found int",
        );
    }

    #[test]
    fn undeclared_world_variables_are_integers() {
        expect_err(
            r#"{"do":[{"set":{"var":"v","value":{"float":1.0}}}]}"#,
            "must be int, found float",
        );
    }

    // Whichever way an undeclared variable reaches the type that does not
    // match, the complaint names it; an int written as one is not blamed on it.
    #[test]
    fn a_mismatch_from_an_undeclared_variable_names_it() {
        let cond = |expr: &str| format!(r#"{{"do":[{{"if":{{"cond":{expr}}}}}]}}"#);
        let hint = "variable 'phase' is not declared here, so it counts as an int";
        for json in [
            cond(r#"{"eq":[{"var":"phase"},{"float":0.0}]}"#),
            cond(r#"{"lt":[{"float":0.0},{"add":[{"int":1},{"var":"phase"}]}]}"#),
            cond(r#"{"eq":[{"mul":[{"var":"phase"},{"float":2.0}]},{"float":0.0}]}"#),
            cond(r#"{"var":"phase"}"#),
            r#"{"do":[{"set":{"var":"phase","value":{"float":1.0}}}]}"#.to_string(),
            r#"{"do":[{"let":{"name":"p","value":{"var":"phase"}}},
                      {"if":{"cond":{"eq":[{"bind":"p"},{"float":1.0}]}}}]}"#
                .to_string(),
        ] {
            expect_err(&json, hint);
        }
        let written = check_json(&cond(
            r#"{"all":[{"eq":[{"var":"phase"},{"int":0}]},{"eq":[{"int":1},{"float":1.0}]}]}"#,
        ))
        .unwrap_err();
        assert!(!written.contains("not declared"), "{written}");
        let typed = check_with_vars(
            "b",
            &serde_json::from_str(&cond(r#"{"eq":[{"var":"phase"},{"float":0.0}]}"#)).unwrap(),
            &declared(r#"{"vars":[{"name":"phase","value":{"int":0}}]}"#),
        )
        .unwrap_err()
        .to_string();
        assert!(!typed.contains("not declared"), "{typed}");
    }

    fn declared(json: &str) -> DeclaredVars {
        DeclaredVars::from_args(&serde_json::from_str(json).expect("vars parse"))
    }

    #[test]
    fn a_declared_variable_carries_its_type() {
        let vars = declared(r#"{"vars":[{"name":"health","value":{"float":100.0}}]}"#);
        check_with_vars(
            "b",
            &serde_json::from_str(r#"{"do":[{"set":{"var":"health","value":{"float":50.0}}}]}"#)
                .unwrap(),
            &vars,
        )
        .expect("a float variable takes a float");

        let e = check_with_vars(
            "b",
            &serde_json::from_str(r#"{"do":[{"set":{"var":"health","value":{"int":50}}}]}"#)
                .unwrap(),
            &vars,
        )
        .expect_err("an int does not fit a float variable")
        .to_string();
        assert!(e.contains("must be float, found int"), "{e}");
    }

    #[test]
    fn a_declared_table_rejects_undeclared_names() {
        let vars = declared(r#"{"vars":[{"name":"health","value":{"float":1.0}}]}"#);
        let e = check_with_vars(
            "b",
            &serde_json::from_str(r#"{"do":[{"set":{"var":"helth","value":{"float":1.0}}}]}"#)
                .unwrap(),
            &vars,
        )
        .expect_err("a misspelled name is caught")
        .to_string();
        assert!(e.contains("undeclared variable 'helth'"), "{e}");
    }

    #[test]
    fn a_declared_vec3_variable_reads_as_a_vector() {
        let vars = declared(r#"{"vars":[{"name":"spawn","value":{"vec3":[0,1,0]}}]}"#);
        check_with_vars(
            "b",
            &serde_json::from_str(
                r#"{"scope":["Prop"],"do":[{"set_transform":{"entity":"self","position":{"var":"spawn"}}}]}"#,
            )
            .unwrap(),
            &vars,
        )
        .expect("a vec3 variable feeds a transform");
    }

    #[test]
    fn a_variable_source_must_name_a_declared_variable() {
        let vars = declared(r#"{"vars":[{"name":"health","value":{"int":0}}]}"#);
        let e = check_with_vars(
            "b",
            &serde_json::from_str(r#"{"on":{"variable":"ghost"}}"#).unwrap(),
            &vars,
        )
        .expect_err("an unknown watched variable is caught")
        .to_string();
        assert!(e.contains("undeclared variable 'ghost'"), "{e}");
    }

    #[test]
    fn duplicate_declarations_are_rejected() {
        let args = serde_json::from_str(
            r#"{"vars":[{"name":"a","value":{"int":0}},{"name":"a","value":{"int":1}}]}"#,
        )
        .unwrap();
        let e = check_variables("v", &args)
            .expect_err("duplicates are caught")
            .to_string();
        assert!(e.contains("duplicate variable 'a'"), "{e}");
    }

    #[test]
    fn an_untyped_declaration_is_rejected() {
        let args = serde_json::from_str(r#"{"vars":[{"name":"a"}]}"#).unwrap();
        let e = check_variables("v", &args)
            .expect_err("an untyped declaration is caught")
            .to_string();
        assert!(e.contains("needs a typed `value`"), "{e}");
    }

    // The spatial expressions: each names a declared query and each operand
    // has a type, so a misspelled query or a mistyped operand is a build error
    // rather than a body that silently answers nothing.
    #[test]
    fn a_spatial_expression_must_name_a_declared_query() {
        for verb in ["nearest", "count_within", "raycast"] {
            expect_err(
                &format!(
                    r#"{{"scope":["Prop"],"do":[{{"let":{{"name":"x","value":{{"{verb}":{{"query":"ghosts","of":"self","radius":{{"float":1.0}},"from":"self","dir":{{"vec3":[0.0,0.0,1.0]}},"distance":{{"float":1.0}}}}}}}}}}]}}"#
                ),
                &format!("`{verb}` names undeclared query 'ghosts'"),
            );
        }
    }

    #[test]
    fn a_spatial_point_takes_a_vector_or_an_entity() {
        let body = |of: &str| {
            format!(
                r#"{{"scope":["Prop"],"queries":[{{"name":"props","has":["Prop"]}}],"do":[{{"let":{{"name":"x","value":{{"nearest":{{"query":"props","of":{of}}}}}}}}}]}}"#
            )
        };
        check_json(&body("\"self\"")).expect("an entity is a point");
        check_json(&body(r#"{"vec3":[0.0,0.0,0.0]}"#)).expect("a vector is a point");
        expect_err(&body(r#"{"int":3}"#), "must be vec3 or entity, found int");
    }

    #[test]
    fn raycast_operands_are_typed() {
        let body = |dir: &str, distance: &str| {
            format!(
                r#"{{"scope":["Prop"],"queries":[{{"name":"props","has":["Prop"]}}],"do":[{{"let":{{"name":"x","value":{{"raycast":{{"query":"props","from":"self","dir":{dir},"distance":{distance}}}}}}}}}]}}"#
            )
        };
        check_json(&body(r#"{"vec3":[0.0,0.0,1.0]}"#, r#"{"float":9.0}"#)).expect("a valid ray");
        expect_err(
            &body(r#"{"float":1.0}"#, r#"{"float":9.0}"#),
            "`raycast` direction must be vec3",
        );
        expect_err(
            &body(r#"{"vec3":[0.0,0.0,1.0]}"#, r#"{"vec3":[0.0,0.0,1.0]}"#),
            "`raycast` distance must be float",
        );
    }

    // `nearest` and `raycast` answer with an entity, `count_within` with a
    // count, and a body that uses one where the other belongs is rejected.
    #[test]
    fn the_spatial_expressions_carry_their_result_types() {
        let query = r#""queries":[{"name":"props","has":["Prop"]}]"#;
        expect_err(
            &format!(
                r#"{{"scope":["Prop"],{query},"do":[{{"despawn":{{"target":{{"count_within":{{"query":"props","of":"self","radius":{{"float":1.0}}}}}}}}}}]}}"#
            ),
            "`despawn` target must be entity, found int",
        );
        check_json(&format!(
            r#"{{"scope":["Prop"],{query},"do":[{{"despawn":{{"target":{{"nearest":{{"query":"props","of":"self"}}}}}}}}]}}"#
        ))
        .expect("nearest answers with an entity");
    }

    // An `after` block is checked like any other node list, in the scope its
    // node sits in: a binding made before the wait is in scope inside it, and
    // one made inside falls out with the block.
    #[test]
    fn an_after_block_is_checked_in_the_scope_it_sits_in() {
        check_json(
            r#"{"do":[{"let":{"name":"n","value":{"int":1}}},
                     {"after":{"seconds":{"float":1.0},
                               "do":[{"set":{"var":"carried","value":{"bind":"n"}}}]}}]}"#,
        )
        .expect("a name bound before the wait is in scope inside the block");

        expect_err(
            r#"{"do":[{"after":{"seconds":{"int":1},"do":[]}}]}"#,
            "`after` seconds must be float",
        );
        expect_err(
            r#"{"do":[{"after":{"seconds":{"float":1.0},"do":[{"teleport":{}}]}}]}"#,
            "unknown node `teleport`",
        );
        expect_err(
            r#"{"do":[{"after":{"seconds":{"float":1.0},"do":[{"let":{"name":"inner","value":{"int":1}}}]}},
                     {"set":{"var":"v","value":{"bind":"inner"}}}]}"#,
            "reads unbound name 'inner'",
        );
    }

    // Waking every dynamic body is a query over `PropBody` walked with
    // `for_each`, and the target has to be an entity.
    #[test]
    fn wake_takes_an_entity_target() {
        check_json(
            r#"{"on":"start","queries":[{"name":"bodies","has":["PropBody"]}],
                "do":[{"for_each":{"query":"bodies","bind":"body",
                                   "do":[{"wake":{"target":{"bind":"body"}}}]}}]}"#,
        )
        .expect("a wake over a body query type checks");
        assert_eq!(
            fault_at(r#"{"on":"start","do":[{"wake":{"target":{"float":1.0}}}]}"#),
            at(&["do", "0", "wake", "target"]),
        );
    }

    // A paddle's tick: a held key steers it, its height is read out of its
    // position, clamped with min and max, and written back as a built vector.
    #[test]
    fn held_keys_and_vector_parts_type_check() {
        check_json(
            r#"{"on":"tick","scope":["Prop"],
                "do":[{"let":{"name":"y","value":{"y":{"position":"self"}}}},
                      {"if":{"cond":{"held":"Up"},"then":[{"set_transform":{"entity":"self",
                        "position":{"vec":[{"float":0.0},
                          {"min":[{"max":[{"bind":"y"},{"float":-4.0}]},{"float":4.0}]},
                          {"abs":{"float":-1.0}}]}}}]}}]}"#,
        )
        .expect("a held-key paddle type checks");
    }

    #[test]
    fn the_new_expressions_reject_the_wrong_operands() {
        expect_err(
            r#"{"do":[{"if":{"cond":{"held":"Upp"}}}]}"#,
            "`held` names unknown key \"Upp\"",
        );
        expect_err(
            r#"{"do":[{"let":{"name":"a","value":{"x":{"float":1.0}}}}]}"#,
            "`x` operand must be vec3, found float",
        );
        expect_err(
            r#"{"do":[{"let":{"name":"a","value":{"vec":[{"float":1.0},{"float":2.0}]}}}]}"#,
            "`vec` takes exactly three numbers",
        );
        expect_err(
            r#"{"do":[{"let":{"name":"a","value":{"vec":[{"float":1.0},{"int":2},{"float":3.0}]}}}]}"#,
            "`vec` component must be float, found int",
        );
        expect_err(
            r#"{"do":[{"let":{"name":"a","value":{"abs":{"bool":true}}}}]}"#,
            "`abs` needs a number, found bool",
        );
        expect_err(
            r#"{"do":[{"let":{"name":"a","value":{"min":[{"float":1.0},{"int":2}]}}}]}"#,
            "`min` cannot mix float and int",
        );
    }

    #[test]
    fn unknown_node_is_rejected() {
        expect_err(r#"{"do":[{"teleport":{}}]}"#, "unknown node `teleport`");
    }

    #[test]
    fn chase_body_type_checks() {
        check_json(
            r#"{"on":"tick","scope":["Prop"],
                "locals":[{"name":"speed","value":{"float":3.0}}],
                "queries":[{"name":"player","has":["Camera3D"]}],
                "do":[
                  {"let":{"name":"target","value":{"first":"player"}}},
                  {"if":{"cond":{"lt":[{"distance":["self",{"bind":"target"}]},{"float":20.0}]},
                         "then":[{"set_transform":{"entity":"self","position":
                           {"add":[{"position":"self"},
                                   {"mul":[{"normalize":{"sub":[{"position":{"bind":"target"}},
                                                               {"position":"self"}]}},
                                           {"mul":[{"local":"speed"},"dt"]}]}]}}}]}}]}"#,
        )
        .expect("the chase example type checks");
    }

    // A node's complaint addresses the node, through however many branch lists
    // it took to reach it: the walk attaches each hop as the error unwinds.
    #[test]
    fn a_node_fault_addresses_the_node_that_carries_it() {
        assert_eq!(
            fault_at(r#"{"on":"start","do":[{"save":{}},{"teleport":{}}]}"#),
            at(&["do", "1", "teleport"]),
        );
        assert_eq!(
            fault_at(
                r#"{"on":"start","do":[{"if":{"cond":{"bool":true},
                     "then":[{"save":{}}],"else":[{"save":{}},{"teleport":{}}]}}]}"#
            ),
            at(&["do", "0", "if", "else", "1", "teleport"]),
        );
    }

    // A field's complaint addresses the field, which is the same path the
    // authored JSON reaches it by.
    #[test]
    fn a_field_fault_addresses_the_field_at_fault() {
        assert_eq!(
            fault_at(r#"{"on":"start","do":[{"if":{"cond":{"int":1}}}]}"#),
            at(&["do", "0", "if", "cond"]),
        );
        assert_eq!(
            fault_at(r#"{"on":"start","do":[{"hide":{"target":{"int":1}}}]}"#),
            at(&["do", "0", "hide", "target"]),
        );
        assert_eq!(
            fault_at(r#"{"on":"start","do":[{"for_each":{"query":"nope","bind":"e"}}]}"#),
            at(&["do", "0", "for_each", "query"]),
        );
    }

    // A declaration's complaint addresses that declaration, not the whole list,
    // so a table with one bad row says which row.
    #[test]
    fn a_declaration_fault_addresses_the_entry_at_fault() {
        assert_eq!(
            fault_at(
                r#"{"scope":["Prop"],"locals":[{"name":"a","value":{"int":0}},{"name":"b"}]}"#
            ),
            at(&["locals", "1", "value"]),
        );
        assert_eq!(
            fault_at(r#"{"queries":[{"name":"q","has":["Nonesuch"]}]}"#),
            at(&["queries", "0", "has"]),
        );
        assert_eq!(fault_at(r#"{"scope":["Nonesuch"]}"#), at(&["scope"]));
        // A watched name is only wrong once a declared table makes it so, so
        // this one needs a world that declares its variables.
        let declared = serde_json::json!({"vars": [{"name": "score", "value": {"int": 0}}]});
        let f = check_with_variables(
            "b",
            &serde_json::from_str(r#"{"on":{"variable":"ghost"},"do":[]}"#).expect("args parse"),
            Some(&declared),
        )
        .expect_err("a watched variable must be declared");
        assert_eq!(f.at, at(&["on", "variable"]));
    }

    // A rule about the asset as a whole has nothing narrower to blame.
    #[test]
    fn a_whole_asset_rule_carries_no_location() {
        assert_eq!(
            fault_at(r#"{"locals":[{"name":"speed","value":{"float":1.0}}]}"#),
            at(&["locals"]),
        );
        let f = check_with_variables(
            "b",
            &serde_json::from_str(r#"{"on":"spawned"}"#).expect("args parse"),
            None,
        )
        .expect_err("a spawned source needs a scope");
        assert_eq!(f.at, at(&["on"]));
    }

    // A build reports the message and nothing else, so locating a fault must not
    // have changed a single character of it.
    #[test]
    fn the_message_reads_the_same_whichever_entry_point_asked() {
        let json = r#"{"on":"start","do":[{"teleport":{}}]}"#;
        let args: Value = serde_json::from_str(json).expect("args parse");
        let text = check("chase", &args)
            .expect_err("expected a validation error")
            .to_string();
        assert_eq!(text, "Behavior 'chase': unknown node `teleport`");
        assert_eq!(
            check_with_variables("chase", &args, None)
                .expect_err("expected a validation error")
                .to_string(),
            text,
        );
    }
}
