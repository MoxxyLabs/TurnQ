//! Zero-GPU curated Foundry Doc Packs: built-in & user-extensible BM25 library
//! API cards auto-matched from workspace `package.json` and config files.
//!
//! Empirical motivation (`P1.M22 E2/A1`): on API-disjoint modern JS/TS holdout
//! tasks (`vitest3`, `zod4`, `effect3`, `react19`), local BM25 doc retrieval
//! delivered `+17.50 pp` accuracy over base (`p = 0.00418`) and `+15.00 pp`
//! over docs-privileged LoRA at `0.35 ms` latency and `$0` GPU cost.

use crate::coding_tools::simple_glob_match;
use crate::foundry::{self, Chunk, FoundryIndex, SearchHit};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Minimum BM25 score required for Turn-0 doc-pack auto-prefetch so generic
/// prompts that do not reference a library API receive zero prompt overhead.
const PREFETCH_MIN_SCORE: f64 = 1.5;
const DEFAULT_PACK_PREFETCH_CHARS: usize = 3_200;
const DEFAULT_PACK_PREFETCH_TOP_K: usize = 2;
const PROJECT_DEPTH: usize = 2;
const PROJECT_DIRS: usize = 200;
const SKIPPED_DIRS: [&str; 6] = ["node_modules", "target", "dist", "build", "vendor", "out"];

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum DocPacksMode {
    #[default]
    Auto,
    Off,
    Explicit(Vec<String>),
}

impl DocPacksMode {
    pub fn parse_cli(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(
                "Doc packs value cannot be empty. Use `auto`, `off`, or comma-separated pack names."
                    .into(),
            );
        }
        match trimmed.to_ascii_lowercase().as_str() {
            "auto" | "on" | "true" => Ok(Self::Auto),
            "off" | "none" | "false" => Ok(Self::Off),
            _ => {
                let mut names = Vec::new();
                for part in trimmed.split(',') {
                    let slug = foundry::normalize_index_name(part)?;
                    if !names.contains(&slug) {
                        names.push(slug);
                    }
                }
                if names.is_empty() {
                    return Err(
                        "Doc packs list must contain at least one pack name, `auto`, or `off`."
                            .into(),
                    );
                }
                Ok(Self::Explicit(names))
            }
        }
    }
}

impl<'de> Deserialize<'de> for DocPacksMode {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Bool(bool),
            Str(String),
            List(Vec<String>),
        }
        match Raw::deserialize(deserializer)? {
            Raw::Bool(true) => Ok(Self::Auto),
            Raw::Bool(false) => Ok(Self::Off),
            Raw::Str(s) => Self::parse_cli(&s).map_err(serde::de::Error::custom),
            Raw::List(items) => {
                if items.is_empty() {
                    return Ok(Self::Off);
                }
                let mut names = Vec::new();
                for item in items {
                    let slug =
                        foundry::normalize_index_name(&item).map_err(serde::de::Error::custom)?;
                    if !names.contains(&slug) {
                        names.push(slug);
                    }
                }
                Ok(Self::Explicit(names))
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DocPack {
    pub name: String,
    pub title: String,
    pub version: String,
    #[serde(default)]
    pub packages: Vec<String>,
    #[serde(default)]
    pub files: Vec<String>,
    pub chunks: Vec<Chunk>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DocPackSummary {
    pub name: String,
    pub title: String,
    pub version: String,
    pub source: String,
    pub packages: Vec<String>,
    pub files: Vec<String>,
    pub cards_count: usize,
}

impl DocPack {
    fn to_foundry_index(&self) -> FoundryIndex {
        FoundryIndex {
            schema_version: 1,
            name: self.name.clone(),
            source_path: format!("doc-pack://{}@{}", self.name, self.version),
            indexed_at_unix: 0,
            files_count: self.chunks.len(),
            commits_count: 0,
            chunks: self.chunks.clone(),
        }
    }
}

fn card(pack: &str, symbol: &str, content: &str) -> Chunk {
    Chunk {
        path: format!("packs/{pack}.md"),
        kind: "doc".to_owned(),
        symbol: symbol.to_owned(),
        start_line: 0,
        end_line: 0,
        content: content.trim().to_owned(),
    }
}

fn packs_dir() -> Option<PathBuf> {
    foundry::foundry_dir().ok().map(|dir| dir.join("packs"))
}

fn load_custom_packs() -> Vec<DocPack> {
    let Some(dir) = packs_dir() else {
        return Vec::new();
    };
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        if let Ok(mut pack) = serde_json::from_str::<DocPack>(&raw) {
            if let Ok(slug) = foundry::normalize_index_name(&pack.name) {
                pack.name = slug;
                out.push(pack);
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// Returns all available doc packs (built-in + custom `~/.turnq/foundry/packs/*.json`).
/// Custom packs with the same name override built-in packs.
pub fn all_packs() -> Vec<DocPack> {
    let mut by_name: BTreeMap<String, DocPack> = BTreeMap::new();
    for pack in builtin_packs() {
        by_name.insert(pack.name.clone(), pack);
    }
    for pack in load_custom_packs() {
        by_name.insert(pack.name.clone(), pack);
    }
    by_name.into_values().collect()
}

pub fn list_pack_summaries() -> Vec<DocPackSummary> {
    let custom_names: BTreeSet<String> = load_custom_packs().into_iter().map(|p| p.name).collect();
    all_packs()
        .into_iter()
        .map(|p| DocPackSummary {
            source: if custom_names.contains(&p.name) {
                "custom".to_owned()
            } else {
                "built-in".to_owned()
            },
            cards_count: p.chunks.len(),
            name: p.name,
            title: p.title,
            version: p.version,
            packages: p.packages,
            files: p.files,
        })
        .collect()
}

pub fn load_pack_as_index(name: &str) -> Option<FoundryIndex> {
    let slug = foundry::normalize_index_name(name).ok()?;
    all_packs()
        .into_iter()
        .find(|p| p.name == slug)
        .map(|p| p.to_foundry_index())
}

/// Detects active doc packs for `workspace` according to `mode`.
pub(crate) fn resolve_active_packs(workspace: &Path, mode: &DocPacksMode) -> Vec<String> {
    let packs = all_packs();
    match mode {
        DocPacksMode::Off => Vec::new(),
        DocPacksMode::Explicit(requested) => {
            let known: BTreeSet<&str> = packs.iter().map(|p| p.name.as_str()).collect();
            requested
                .iter()
                .filter_map(|name| foundry::normalize_index_name(name).ok())
                .filter(|slug| known.contains(slug.as_str()))
                .collect()
        }
        DocPacksMode::Auto => {
            let detected_deps = collect_workspace_packages(workspace);
            let mut active = Vec::new();
            for pack in &packs {
                let pkg_hit = pack
                    .packages
                    .iter()
                    .any(|pkg| detected_deps.contains(pkg.as_str()));
                let file_hit = pack
                    .files
                    .iter()
                    .any(|pat| workspace_matches_pattern(workspace, pat));
                if pkg_hit || file_hit {
                    active.push(pack.name.clone());
                }
            }
            active
        }
    }
}

pub fn search_packs(pack_names: &[String], query: &str, top_k: usize) -> Vec<SearchHit> {
    if query.trim().is_empty() || top_k == 0 {
        return Vec::new();
    }
    let packs = all_packs();
    let scope: Vec<&DocPack> = if pack_names.is_empty() {
        packs.iter().collect()
    } else {
        let wanted: BTreeSet<String> = pack_names
            .iter()
            .filter_map(|n| foundry::normalize_index_name(n).ok())
            .collect();
        packs.iter().filter(|p| wanted.contains(&p.name)).collect()
    };

    let mut all_hits = Vec::new();
    for pack in scope {
        let idx = pack.to_foundry_index();
        all_hits.extend(foundry::search_index(&idx, query, top_k));
    }
    all_hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.index.cmp(&b.index))
            .then_with(|| a.symbol.cmp(&b.symbol))
    });
    all_hits.truncate(top_k);
    all_hits
}

/// Turn-0 compact doc-pack prefetch: retrieves up to `top_k = 2` high-confidence
/// API cards from active doc packs and returns `None` when nothing clears the
/// relevance threshold.
pub(crate) fn prefetch_doc_pack(query: &str, active_packs: &[String]) -> Option<String> {
    if active_packs.is_empty() || query.trim().len() < 4 {
        return None;
    }
    let hits: Vec<SearchHit> = search_packs(active_packs, query, DEFAULT_PACK_PREFETCH_TOP_K)
        .into_iter()
        .filter(|h| h.score >= PREFETCH_MIN_SCORE)
        .collect();
    if hits.is_empty() {
        return None;
    }
    let pack = foundry::format_context_pack(&hits, DEFAULT_PACK_PREFETCH_CHARS);
    if pack.is_empty() {
        None
    } else {
        Some(pack)
    }
}

fn collect_workspace_packages(workspace: &Path) -> BTreeSet<String> {
    let mut deps = BTreeSet::new();
    for dir in project_dirs(workspace) {
        let Ok(file) = fs::File::open(dir.join("package.json")) else {
            continue;
        };
        let mut text = String::new();
        if file.take(1 << 20).read_to_string(&mut text).is_err() {
            continue;
        }
        let Ok(manifest) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        for field in [
            "dependencies",
            "devDependencies",
            "peerDependencies",
            "optionalDependencies",
        ] {
            if let Some(obj) = manifest.get(field).and_then(Value::as_object) {
                for key in obj.keys() {
                    deps.insert(key.clone());
                }
            }
        }
    }
    deps
}

fn project_dirs(workspace: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut level = vec![workspace.to_path_buf()];
    let mut visited = 0;
    for depth in 0..=PROJECT_DEPTH {
        let mut next = Vec::new();
        for dir in level {
            visited += 1;
            if visited > PROJECT_DIRS {
                return found;
            }
            if dir.join("package.json").is_file() {
                found.push(dir.clone());
            }
            if depth == PROJECT_DEPTH {
                continue;
            }
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.filter_map(Result::ok).take(512) {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.starts_with('.') || SKIPPED_DIRS.contains(&name.as_ref()) {
                    continue;
                }
                if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                    next.push(entry.path());
                }
            }
        }
        level = next;
    }
    found
}

fn workspace_matches_pattern(workspace: &Path, pattern: &str) -> bool {
    let normalized = pattern.replace('\\', "/");
    if !normalized.contains('*') && !normalized.contains('?') {
        return workspace.join(&normalized).exists();
    }
    let (dir, name_pattern) = match normalized.rsplit_once('/') {
        Some((parent, file)) => (workspace.join(parent), file),
        None => (workspace.to_path_buf(), normalized.as_str()),
    };
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries
        .filter_map(Result::ok)
        .take(512)
        .any(|entry| simple_glob_match(name_pattern, &entry.file_name().to_string_lossy()))
}

// ---------------------------------------------------------------------------
// Built-In Curated JS/TS Doc Packs
// ---------------------------------------------------------------------------

fn builtin_packs() -> Vec<DocPack> {
    vec![
        pack_vitest3(),
        pack_zod4(),
        pack_effect3(),
        pack_react19(),
        pack_nextjs16(),
        pack_threejs(),
        pack_shadcn(),
        pack_tailwind4(),
        pack_drizzle(),
        pack_vite6(),
    ]
}

fn pack_vitest3() -> DocPack {
    DocPack {
        name: "vitest3".into(),
        title: "Vitest 3.x".into(),
        version: "3.x".into(),
        packages: vec!["vitest".into()],
        files: vec!["vitest.config.*".into()],
        chunks: vec![
            card(
                "vitest3",
                "vi.hoisted and vi.mock factory hoisting",
                "Vitest 3 hoists `vi.mock()` above static `import` statements. Any variable referenced inside a `vi.mock()` factory MUST be created via `vi.hoisted(() => ...)`:\n\
                 ```ts\n\
                 const mocks = vi.hoisted(() => ({ send: vi.fn() }));\n\
                 vi.mock('./mailer', () => ({ send: mocks.send }));\n\
                 ```\n\
                 For spying on real module exports without replacing implementations, Vitest 3 supports `vi.mock('./mod', { spy: true })` (wraps exports with `vi.fn` while keeping original behavior). Use `vi.importActual<typeof import('./mod')>('./mod')` for partial mocks.",
            ),
            card(
                "vitest3",
                "expect.poll and vi.waitFor async assertions",
                "Vitest 3 provides `expect.poll(() => fn(), { interval, timeout })` to retry an assertion until it passes (returns a Promise you MUST `await`):\n\
                 ```ts\n\
                 await expect.poll(() => store.count, { timeout: 2000, interval: 50 }).toBe(3);\n\
                 ```\n\
                 Unlike `vi.waitFor`, `expect.poll` integrates directly with Vitest matchers and fails cleanly if the getter throws. For multi-statement polling or custom checks, use `await vi.waitFor(() => { expect(a).toBe(1); }, { timeout: 1000 })`. Do NOT pass an async function returning a rejected matcher without awaiting.",
            ),
            card(
                "vitest3",
                "vi.useFakeTimers and async timer advancement",
                "When testing promises/microtasks scheduled inside `setTimeout` or `setInterval`, use the async variants in Vitest 3:\n\
                 - `await vi.advanceTimersByTimeAsync(ms)` (flushes microtasks between timer ticks)\n\
                 - `await vi.runAllTimersAsync()` or `await vi.advanceTimersToNextTimerAsync()`\n\
                 Always call `vi.useRealTimers()` in `afterEach` (or `onTestFinished(() => vi.useRealTimers())`). Calling synchronous `vi.advanceTimersByTime` with promise chains causes unhandled microtask timing flakes.",
            ),
            card(
                "vitest3",
                "test.extend typed fixtures and onTestFinished",
                "Define reusable scoped fixtures with `test.extend<MyFixtures>({ ... })`:\n\
                 ```ts\n\
                 const myTest = test.extend<{ db: Db }>({\n\
                   db: async ({}, use) => {\n\
                     const db = await createDb();\n\
                     await use(db);\n\
                     await db.close();\n\
                   },\n\
                 });\n\
                 ```\n\
                 Note: fixture functions MUST destructure their first argument (`{}` or `{ otherFixture }`) so Vitest detects dependencies statically. For per-test teardown inside a test body, use `onTestFinished(() => cleanup())` (runs in LIFO order even if the test fails).",
            ),
            card(
                "vitest3",
                "vi.spyOn, mockReset vs restoreAllMocks vs clearAllMocks",
                "Know the Vitest 3 mock cleanup semantics:\n\
                 - `vi.clearAllMocks()`: clears call history (`mock.calls`) only; keeps mock implementation.\n\
                 - `vi.resetAllMocks()`: clears history AND resets implementations to empty no-op (`undefined`).\n\
                 - `vi.restoreAllMocks()`: restores `vi.spyOn` spies to original implementations (and resets `vi.fn()` mocks created in Vitest 3 only if `restoreMocks: true` or via `mockRestore()`).\n\
                 For env/globals, pair `vi.stubEnv('API_KEY', 'x')` / `vi.stubGlobal('fetch', mockFetch)` with `vi.unstubAllEnvs()` / `vi.unstubAllGlobals()`.",
            ),
            card(
                "vitest3",
                "vitest.config workspace projects and test.for",
                "In Vitest 3+, prefer `test.for(cases)` over `test.each(cases)` when you need the test context (`({ expect }) => ...`) as the second argument: `test.for([[1, 2, 3]])('adds %i + %i', ([a, b, sum], { expect }) => expect(a + b).toBe(sum))`.\n\
                 For multi-project configs, `test.workspace` (Vitest 3.0) / `test.projects` (Vitest 3.2+) defines inline project entries inside `defineConfig({ test: { workspace: [...] } })` instead of deprecated `environmentMatchGlobs`.",
            ),
        ],
    }
}

fn pack_zod4() -> DocPack {
    DocPack {
        name: "zod4".into(),
        title: "Zod 4.x".into(),
        version: "4.x".into(),
        packages: vec!["zod".into()],
        files: vec![],
        chunks: vec![
            card(
                "zod4",
                "Top-level string format schemas (z.email, z.uuid, z.url, z.iso)",
                "Zod 4 promotes string formats to top-level schema constructors (deprecating `z.string().email()`, `.uuid()`, `.url()`, `.datetime()`, `.ip()`):\n\
                 - `z.email()`, `z.uuid()`, `z.uuidv4()`, `z.url()`, `z.hostname()`, `z.base64()`\n\
                 - `z.ipv4()`, `z.ipv6()`, `z.cidrv4()`, `z.cidrv6()`\n\
                 - `z.iso.datetime()`, `z.iso.date()`, `z.iso.time()`, `z.iso.duration()`\n\
                 - `z.stringbool()` parses `'true'/'false'/'1'/'0'/'yes'/'no'` into boolean.\n\
                 Example: `const User = z.object({ id: z.uuid(), email: z.email(), createdAt: z.iso.datetime() });`.",
            ),
            card(
                "zod4",
                "Unified error customization param (replaces invalid_type_error / errorMap)",
                "Zod 4 removes `invalid_type_error`, `required_error`, `message`, and `errorMap` options in favor of a single `error` parameter:\n\
                 ```ts\n\
                 z.string({ error: 'Must be text' });\n\
                 z.string({ error: (iss) => iss.input === undefined ? 'Required' : 'Invalid string' });\n\
                 z.number().min(5, { error: 'At least 5' });\n\
                 ```\n\
                 Return `undefined` from an `error` function to fall back to the default message.",
            ),
            card(
                "zod4",
                "z.strictObject, z.looseObject, z.record 2-arg, and .extend (no .merge)",
                "Zod 4 object and record breaking changes:\n\
                 - Use `z.strictObject({ ... })` instead of `z.object(...).strict()`, and `z.looseObject({ ... })` instead of `.passthrough()`.\n\
                 - `z.record(keySchema, valueSchema)` NOW REQUIRES 2 arguments (`z.record(z.string(), z.number())`). Single-argument `z.record(z.number())` is removed!\n\
                 - `.merge()` is removed; use `Base.extend(Extra.shape)` or `z.object({ ...Base.shape, ...Extra.shape })`.\n\
                 - `.default(val)` short-circuits on `undefined` and expects the *output* type; use `.prefault(val)` if the default should pass through input parsing/transforms.",
            ),
            card(
                "zod4",
                "z.treeifyError, z.prettifyError, z.flattenError (replaces .format / .flatten)",
                "In Zod 4, `error.format()` and `error.flatten()` on `ZodError` are deprecated. Use top-level helpers:\n\
                 - `z.treeifyError(err)` -> structured nested error tree (`{ errors: string[], properties: { ... } }`)\n\
                 - `z.flattenError(err)` -> `{ formErrors: string[], fieldErrors: Record<string, string[]> }`\n\
                 - `z.prettifyError(err)` -> human-readable multi-line string with paths.",
            ),
            card(
                "zod4",
                "z.toJSONSchema, .meta(), z.codec, and z.function v4 syntax",
                "Zod 4 native features & breaking APIs:\n\
                 - `z.toJSONSchema(schema)` exports JSON Schema natively (no `zod-to-json-schema` needed); attach metadata via `.meta({ id, title, description })`.\n\
                 - `z.codec(inSchema, outSchema, { decode, encode })` defines bidirectional transforms (`z.decode` / `z.encode`).\n\
                 - `z.function({ input: [z.string()], output: z.number() }).implement((s) => s.length)` replaces v3 `z.function().args(...).returns(...)`.\n\
                 - `z.file().min(1).max(5_000_000).mime(['image/png'])` validates `File` instances.",
            ),
        ],
    }
}

fn pack_effect3() -> DocPack {
    DocPack {
        name: "effect3".into(),
        title: "Effect 3.x".into(),
        version: "3.x".into(),
        packages: vec![
            "effect".into(),
            "@effect/schema".into(),
            "@effect/platform".into(),
        ],
        files: vec![],
        chunks: vec![
            card(
                "effect3",
                "Effect.gen uses yield* directly (no _ adapter)",
                "In Effect 3.x, `Effect.gen` yields effects directly with `yield*` — do NOT use the deprecated `function* (_)` adapter:\n\
                 ```ts\n\
                 import { Effect } from 'effect';\n\
                 const program = Effect.gen(function* () {\n\
                   const user = yield* fetchUser(id);\n\
                   const posts = yield* fetchPosts(user.id);\n\
                   return { user, posts };\n\
                 });\n\
                 ```\n\
                 Short-circuit failures with `return yield* Effect.fail(new MyError(...))` so TypeScript narrows the return type.",
            ),
            card(
                "effect3",
                "Data.TaggedError and Effect.catchTag / catchTags",
                "Model typed domain errors with `Data.TaggedError('TagName')<{ ... }> {}` (yieldable directly without `Effect.fail`):\n\
                 ```ts\n\
                 import { Data, Effect } from 'effect';\n\
                 class NotFoundError extends Data.TaggedError('NotFoundError')<{ readonly id: string }> {}\n\
                 const recovered = program.pipe(\n\
                   Effect.catchTag('NotFoundError', (e) => Effect.succeed(fallback(e.id)))\n\
                 );\n\
                 ```\n\
                 Use `Effect.catchTags({ NotFoundError: ..., TimeoutError: ... })` to handle multiple tagged errors cleanly.",
            ),
            card(
                "effect3",
                "Context.Tag and Layer dependency injection",
                "Define services with `Context.Tag` and wire them with `Layer`:\n\
                 ```ts\n\
                 import { Context, Effect, Layer } from 'effect';\n\
                 class Mailer extends Context.Tag('Mailer')<Mailer, { readonly send: (to: string) => Effect.Effect<void> }>() {}\n\
                 const MailerLive = Layer.succeed(Mailer, { send: (to) => Effect.log(`sent to ${to}`) });\n\
                 const runnable = program.pipe(Effect.provide(MailerLive));\n\
                 ```\n\
                 Use `Layer.effect(Tag, effect)` when construction is effectful, `Layer.scoped(Tag, scopedEffect)` for resources needing cleanup, and `Layer.mergeAll(L1, L2)` to combine independent layers.",
            ),
            card(
                "effect3",
                "Schema from effect (unified package)",
                "In Effect 3.10+, `Schema` is exported directly from `'effect'` (no separate `@effect/schema` import needed):\n\
                 ```ts\n\
                 import { Schema } from 'effect';\n\
                 const User = Schema.Struct({ id: Schema.String, age: Schema.Number.pipe(Schema.int(), Schema.positive()) });\n\
                 type User = typeof User.Type;\n\
                 const decode = Schema.decodeUnknown(User); // returns Effect<User, ParseError>\n\
                 const decodeSync = Schema.decodeUnknownSync(User);\n\
                 ```\n\
                 Use `Schema.TaggedStruct('Kind', { ... })` for discriminated unions and `Schema.transform(From, To, { decode, encode })` for conversions.",
            ),
            card(
                "effect3",
                "Resource safety (Effect.acquireRelease + Scope) and Concurrency",
                "Manage lifecycles with `Effect.acquireRelease(acquire, release)` and close the scope with `Effect.scoped(effect)`:\n\
                 ```ts\n\
                 const withConn = Effect.scoped(\n\
                   Effect.gen(function* () {\n\
                     const conn = yield* Effect.acquireRelease(openConn(), (c) => Effect.promise(() => c.close()));\n\
                     return yield* query(conn);\n\
                   })\n\
                 );\n\
                 ```\n\
                 Run effects concurrently with `Effect.all(effects, { concurrency: 'unbounded' })` or `{ concurrency: 4 }`. Retry with `Effect.retry(Schedule.exponential('100 millis').pipe(Schedule.compose(Schedule.recurs(3))))`.",
            ),
        ],
    }
}

fn pack_react19() -> DocPack {
    DocPack {
        name: "react19".into(),
        title: "React 19.x".into(),
        version: "19.x".into(),
        packages: vec!["react".into(), "react-dom".into()],
        files: vec![],
        chunks: vec![
            card(
                "react19",
                "useActionState and useFormStatus (replaces useFormState)",
                "React 19 replaces `ReactDOM.useFormState` with `useActionState` from `'react'`, returning `[state, formAction, isPending]`:\n\
                 ```tsx\n\
                 import { useActionState } from 'react';\n\
                 import { useFormStatus } from 'react-dom';\n\
                 const [state, formAction, isPending] = useActionState(async (prev, formData) => {\n\
                   return await submitItem(formData);\n\
                 }, initialState);\n\
                 ```\n\
                 Important: `useFormStatus()` MUST be called inside a child component rendered INSIDE `<form action={formAction}>`, NOT in the component that renders `<form>` itself.",
            ),
            card(
                "react19",
                "ref as a regular prop and ref cleanup functions (forwardRef deprecated)",
                "In React 19, function components accept `ref` directly as a prop — `forwardRef` is no longer needed:\n\
                 ```tsx\n\
                 function TextInput({ ref, ...props }: React.ComponentProps<'input'>) {\n\
                   return <input ref={ref} {...props} />;\n\
                 }\n\
                 ```\n\
                 Ref callbacks may return a cleanup function (called on unmount or ref change, like `useEffect`): `ref={(node) => { obs.observe(node); return () => obs.disconnect(); }}`. Do not return non-function values from ref callbacks (avoid implicit arrow returns like `ref={el => (myRef.current = el)}`).",
            ),
            card(
                "react19",
                "use(promiseOrContext) and Context provider shorthand",
                "React 19 adds `use(resource)` which can be called conditionally (inside `if`/loops) unlike Hooks:\n\
                 - `const theme = use(ThemeContext);` reads context conditionally.\n\
                 - `const data = use(dataPromise);` suspends until resolved (must be wrapped in `<Suspense>` + ErrorBoundary; pass a cached/prop promise, do NOT create a new promise during render).\n\
                 - Render `<ThemeContext value=\"dark\">` directly instead of `<ThemeContext.Provider value=\"dark\">`.",
            ),
            card(
                "react19",
                "useOptimistic and async startTransition",
                "Use `useOptimistic(currentState, (state, optimisticValue) => nextState)` inside an async Transition or `<form action={...}>`:\n\
                 ```tsx\n\
                 const [optimisticItems, addOptimistic] = useOptimistic(items, (cur, item) => [...cur, item]);\n\
                 async function handleAdd(formData: FormData) {\n\
                   const title = String(formData.get('title'));\n\
                   addOptimistic({ id: 'temp', title });\n\
                   await saveItem(title);\n\
                 }\n\
                 ```\n\
                 In React 19, `startTransition(async () => { await ... })` natively tracks pending state across awaits (`const [isPending, startTransition] = useTransition()`).",
            ),
            card(
                "react19",
                "useDeferredValue initialValue and native Document Metadata",
                "React 19 updates:\n\
                 - `useDeferredValue(value, initialValue)` accepts an optional second argument for the initial render before deferring updates.\n\
                 - `<title>`, `<meta>`, and `<link>` rendered inside any component are automatically hoisted to `<head>` (no `react-helmet` required for standard metadata).\n\
                 - `useRef<T>(initialValue)` in `@types/react` 19 always requires an explicit initial argument (e.g. `useRef<HTMLDivElement | null>(null)`).",
            ),
        ],
    }
}

fn pack_nextjs16() -> DocPack {
    DocPack {
        name: "nextjs16".into(),
        title: "Next.js 16.x".into(),
        version: "16.x".into(),
        packages: vec!["next".into()],
        files: vec!["next.config.*".into()],
        chunks: vec![
            card(
                "nextjs16",
                "Async Request APIs (await params, searchParams, cookies, headers)",
                "In Next.js 15/16, dynamic request APIs are strictly asynchronous (synchronous access throws):\n\
                 ```tsx\n\
                 export default async function Page({\n\
                   params,\n\
                   searchParams,\n\
                 }: { params: Promise<{ slug: string }>; searchParams: Promise<{ q?: string }> }) {\n\
                   const { slug } = await params;\n\
                   const { q } = await searchParams;\n\
                   const cookieStore = await cookies();\n\
                   const headerList = await headers();\n\
                 }\n\
                 ```\n\
                 Same applies to `generateMetadata`, `Route Handlers` (`context.params` is a `Promise`), and `await draftMode()`.",
            ),
            card(
                "nextjs16",
                "use cache directive, cacheLife, cacheTag, revalidateTag and updateTag",
                "Next.js 16 enables explicit component/function caching via `cacheComponents: true` in `next.config.ts` (replacing `experimental.ppr`) and the `'use cache'` directive:\n\
                 ```ts\n\
                 import { cacheLife, cacheTag, revalidateTag, updateTag } from 'next/cache';\n\
                 async function getCatalog() {\n\
                   'use cache';\n\
                   cacheLife('hours');\n\
                   cacheTag('catalog');\n\
                   return db.catalog.findMany();\n\
                 }\n\
                 ```\n\
                 Breaking change in Next.js 16: `revalidateTag(tag, 'max')` now takes a second `cacheLife` profile argument for stale-while-revalidate; inside Server Actions when you need read-your-own-writes immediate expiration, call `updateTag('catalog')`.",
            ),
            card(
                "nextjs16",
                "proxy.ts replaces middleware.ts",
                "Next.js 16 renames `middleware.ts` to `proxy.ts` (Node.js runtime by default) with exported function `proxy`:\n\
                 ```ts\n\
                 import { NextRequest, NextResponse } from 'next/server';\n\
                 export function proxy(request: NextRequest) {\n\
                   return NextResponse.next();\n\
                 }\n\
                 export const config = { matcher: ['/dashboard/:path*'] };\n\
                 ```\n\
                 Do not use deprecated `experimental.middlewarePrefetch` or `middleware.ts` for new Next.js 16 code.",
            ),
            card(
                "nextjs16",
                "after(), connection(), forbidden(), unauthorized(), and Route Handlers",
                "Next.js 15/16 server utilities from `'next/server'` and `'next/navigation'`:\n\
                 - `after(() => logAnalytics(...))` from `'next/server'` runs work after the response finishes streaming.\n\
                 - `await connection()` from `'next/server'` opts a component/handler into dynamic rendering (replaces `unstable_noStore`).\n\
                 - `GET` Route Handlers are uncached by default; opt into static caching with `export const dynamic = 'force-static'`.\n\
                 - `next/form` (`import Form from 'next/form'`) provides client-side navigation and prefetching for GET forms.",
            ),
        ],
    }
}

fn pack_threejs() -> DocPack {
    DocPack {
        name: "threejs".into(),
        title: "Three.js (WebGPU / TSL / r170+)".into(),
        version: "0.170+".into(),
        packages: vec![
            "three".into(),
            "@react-three/fiber".into(),
            "@react-three/drei".into(),
        ],
        files: vec![],
        chunks: vec![
            card(
                "threejs",
                "WebGPURenderer and TSL (Three Shading Language)",
                "Modern Three.js WebGPU setup imports from `'three/webgpu'` and `'three/tsl'`:\n\
                 ```ts\n\
                 import * as THREE from 'three/webgpu';\n\
                 import { Fn, uniform, positionLocal, color, mix, time } from 'three/tsl';\n\
                 const renderer = new THREE.WebGPURenderer({ antialias: true });\n\
                 await renderer.init(); // REQUIRED before first render()\n\
                 const mat = new THREE.MeshStandardNodeMaterial();\n\
                 const pulse = uniform(0.5);\n\
                 mat.colorNode = mix(color(0x1144ff), color(0xff4411), time.sin().mul(pulse).add(0.5));\n\
                 renderer.setAnimationLoop(() => renderer.render(scene, camera));\n\
                 ```\n\
                 `WebGPURenderer` automatically falls back to WebGL 2 when WebGPU is unavailable; always `await renderer.init()` before calling `renderer.render(...)`.",
            ),
            card(
                "threejs",
                "ColorManagement, SRGBColorSpace, and addons imports",
                "Modern Three.js breaking changes (r152+ through r175+):\n\
                 - `renderer.outputEncoding` and `THREE.sRGBEncoding` are REMOVED. Use `renderer.outputColorSpace = THREE.SRGBColorSpace` and `texture.colorSpace = THREE.SRGBColorSpace` (for color/albedo maps; keep normal/roughness/metalness maps linear `THREE.NoColorSpace`).\n\
                 - `THREE.ColorManagement.enabled = true` is the default.\n\
                 - Import controls/loaders from `'three/addons/...'` (e.g. `import { OrbitControls } from 'three/addons/controls/OrbitControls.js'`, `GLTFLoader` from `'three/addons/loaders/GLTFLoader.js'`) instead of `'three/examples/jsm/...'`.",
            ),
            card(
                "threejs",
                "InstancedMesh updates and GPU resource disposal",
                "For rendering many meshes efficiently, use `THREE.InstancedMesh(geometry, material, count)`:\n\
                 - Update transforms via `mesh.setMatrixAt(i, dummy.matrix)` and set `mesh.instanceMatrix.needsUpdate = true`.\n\
                 - Update per-instance colors via `mesh.setColorAt(i, col)` and set `if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true`.\n\
                 - Prevent WebGL/WebGPU memory leaks on teardown/unmount by explicitly calling `.dispose()` on every created `BufferGeometry`, `Material`, `Texture`, `RenderTarget`, and `renderer.dispose()`.",
            ),
            card(
                "threejs",
                "PBR environment lighting with PMREMGenerator and ACESFilmicToneMapping",
                "Realistic PBR materials (`MeshStandardMaterial` / `MeshPhysicalMaterial`) require an environment map (`scene.environment`) to avoid black metallic surfaces:\n\
                 ```ts\n\
                 import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';\n\
                 const pmrem = new THREE.PMREMGenerator(renderer);\n\
                 scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;\n\
                 renderer.toneMapping = THREE.ACESFilmicToneMapping;\n\
                 renderer.toneMappingExposure = 1.0;\n\
                 pmrem.dispose();\n\
                 ```",
            ),
        ],
    }
}

fn pack_shadcn() -> DocPack {
    DocPack {
        name: "shadcn".into(),
        title: "shadcn/ui (Tailwind v4 + React 19)".into(),
        version: "2.x".into(),
        packages: vec![
            "class-variance-authority".into(),
            "tailwind-merge".into(),
            "radix-ui".into(),
            "@radix-ui/react-slot".into(),
            "@radix-ui/react-dialog".into(),
        ],
        files: vec!["components.json".into()],
        chunks: vec![
            card(
                "shadcn",
                "cn() utility, cva variants, data-slot, and React 19 ref-as-prop",
                "Modern shadcn/ui components target React 19 and Tailwind v4:\n\
                 - Compose class names with `cn(...inputs)` (`twMerge(clsx(inputs))`).\n\
                 - Use `data-slot=\"button\"` attributes and regular function components with `React.ComponentProps<'button'>` (no `React.forwardRef`).\n\
                 - Support polymorphic composition via `asChild` + `Slot` (`import { Slot } from '@radix-ui/react-slot'` or `import { Slot as SlotPrimitive } from 'radix-ui'`).\n\
                 - Extract variant prop types with `VariantProps<typeof buttonVariants>` from `class-variance-authority`.",
            ),
            card(
                "shadcn",
                "Tailwind v4 CSS variables (@theme inline, oklch) and Sonner toast",
                "In shadcn/ui with Tailwind v4:\n\
                 - Theme tokens live in CSS `:root` / `.dark` as `oklch(...)` values mapped inside `@theme inline { --color-background: var(--background); --color-foreground: var(--foreground); ... }` (no `hsl(var(--...))` wrapper in `tailwind.config.js`).\n\
                 - `Toast` / `useToast` is deprecated in shadcn/ui; use `Sonner` (`import { toast } from 'sonner'` + `<Toaster />` from `@/components/ui/sonner`).\n\
                 - For validated forms, pair `react-hook-form` with `@hookform/resolvers/zod` (`zodResolver(schema)`) and shadcn `<Form>` / `<FormField>` / `<FormControl>`.",
            ),
        ],
    }
}

fn pack_tailwind4() -> DocPack {
    DocPack {
        name: "tailwind4".into(),
        title: "Tailwind CSS 4.x".into(),
        version: "4.x".into(),
        packages: vec![
            "tailwindcss".into(),
            "@tailwindcss/vite".into(),
            "@tailwindcss/postcss".into(),
        ],
        files: vec![],
        chunks: vec![
            card(
                "tailwind4",
                "CSS-first @import tailwindcss, @theme, and @custom-variant dark",
                "Tailwind CSS v4 replaces `tailwind.config.js` and `@tailwind base/components/utilities` with CSS directives:\n\
                 ```css\n\
                 @import \"tailwindcss\";\n\
                 @custom-variant dark (&:where(.dark, .dark *));\n\
                 @theme {\n\
                   --color-brand: oklch(0.62 0.21 255);\n\
                   --font-display: \"Satoshi\", sans-serif;\n\
                 }\n\
                 ```\n\
                 Define custom utility classes with `@utility tab-4 { tab-size: 4; }` (works with responsive/hover variants) instead of `@layer utilities`. Use `@tailwindcss/vite` for Vite or `@tailwindcss/postcss` for PostCSS.",
            ),
            card(
                "tailwind4",
                "Tailwind v4 renamed utilities, CSS variable syntax, and important suffix",
                "Breaking utility changes in Tailwind CSS v4:\n\
                 - Important modifier moved to the END: `flex!` and `bg-red-500!` (NOT `!flex`).\n\
                 - CSS variable shorthand uses parentheses: `bg-(--brand)` and `fill-(--icon)` (NOT `bg-[--brand]`).\n\
                 - Renamed scale utilities: `shadow-sm` -> `shadow-xs`, `shadow` -> `shadow-sm`, `rounded-sm` -> `rounded-xs`, `rounded` -> `rounded-sm`, `blur-sm` -> `blur-xs`, `outline-none` -> `outline-hidden`, `ring` -> `ring-3` (default `ring` is now 1px!).\n\
                 - Gradients: `bg-linear-to-r` replaces `bg-gradient-to-r`. Container queries (`@container`, `@md:grid-cols-2`) are built-in.",
            ),
        ],
    }
}

fn pack_drizzle() -> DocPack {
    DocPack {
        name: "drizzle".into(),
        title: "Drizzle ORM 0.36+".into(),
        version: "0.36+".into(),
        packages: vec!["drizzle-orm".into()],
        files: vec!["drizzle.config.*".into()],
        chunks: vec![
            card(
                "drizzle",
                "Table extraConfig returns an array (v0.36+) and inferred types",
                "In Drizzle ORM 0.36+, the third argument (`extraConfig`) of `pgTable`/`sqliteTable`/`mysqlTable` returns an ARRAY (object return is deprecated):\n\
                 ```ts\n\
                 export const users = pgTable('users', {\n\
                   id: serial('id').primaryKey(),\n\
                   email: text('email').notNull(),\n\
                 }, (t) => [\n\
                   uniqueIndex('users_email_idx').on(t.email),\n\
                 ]);\n\
                 type User = typeof users.$inferSelect;\n\
                 type NewUser = typeof users.$inferInsert;\n\
                 ```",
            ),
            card(
                "drizzle",
                "Transactions, onConflictDoUpdate, returning(), and drizzle.config.ts",
                "Drizzle ORM query & config patterns:\n\
                 - Use `await db.transaction(async (tx) => { ... })` and run ALL queries on `tx` (never `db`) inside the callback; throw to roll back (or call `tx.rollback()`).\n\
                 - Upsert with `db.insert(users).values(row).onConflictDoUpdate({ target: users.email, set: { name: row.name } }).returning()`.\n\
                 - Always parameterize raw fragments with the `sql` tagged template (`sql\\`${users.age} > ${minAge}\\``); never interpolate user strings via `sql.raw`.\n\
                 - `drizzle.config.ts` uses `defineConfig({ dialect: 'postgresql' | 'sqlite' | 'mysql', schema: './src/db/schema.ts', out: './drizzle', dbCredentials: { url: process.env.DATABASE_URL! } })`.",
            ),
        ],
    }
}

fn pack_vite6() -> DocPack {
    DocPack {
        name: "vite6".into(),
        title: "Vite 6.x".into(),
        version: "6.x".into(),
        packages: vec!["vite".into()],
        files: vec!["vite.config.*".into()],
        chunks: vec![
            card(
                "vite6",
                "Vite 6 resolve.conditions, server.allowedHosts, and import.meta.glob",
                "Key Vite 6 breaking changes and modern APIs:\n\
                 - `resolve.conditions` no longer auto-appends default conditions when overridden; spread `defaultClientConditions` / `defaultServerConditions` from `'vite'` if customizing.\n\
                 - `import.meta.glob('./*.md', { query: '?raw', import: 'default' })` replaces deprecated `{ as: 'raw' }`.\n\
                 - `server.allowedHosts` restricts Host header access in Vite 6.0.9+ (set `allowedHosts: true` or explicit hostnames for reverse-proxied dev servers).\n\
                 - Sass defaults to the modern compiler API (`sass-embedded`); avoid legacy `api: 'legacy'`.",
            ),
            card(
                "vite6",
                "Vite 6 Environment API",
                "Vite 6 introduces the Environment API (`environments: { client, ssr, ... }`) so plugins and dev servers can target multiple runtimes:\n\
                 - Plugins can inspect `this.environment` in `resolveId`/`load`/`transform` and filter execution via `applyToEnvironment(environment)`.\n\
                 - Use `createRunnableDevEnvironment` or `server.environments.ssr` instead of legacy `server.ssrLoadModule` when building custom SSR/edge integrations.",
            ),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_detects_js_ts_packs_from_package_json_and_marker_files() {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).unwrap();
        let root = std::env::temp_dir().join(format!(
            "turnq-docpacks-detect-{}",
            u64::from_ne_bytes(rand)
        ));
        fs::create_dir_all(root.join("apps/web")).unwrap();
        fs::write(
            root.join("package.json"),
            r#"{"devDependencies":{"vitest":"^3.1.0","tailwindcss":"^4.0.0"}}"#,
        )
        .unwrap();
        fs::write(
            root.join("apps/web/package.json"),
            r#"{"dependencies":{"zod":"^4.0.0","three":"^0.174.0","react":"^19.0.0"}}"#,
        )
        .unwrap();
        fs::write(root.join("components.json"), r#"{"style":"new-york"}"#).unwrap();

        let active = resolve_active_packs(&root, &DocPacksMode::Auto);
        for expected in [
            "vitest3",
            "tailwind4",
            "zod4",
            "threejs",
            "react19",
            "shadcn",
        ] {
            assert!(
                active.iter().any(|p| p == expected),
                "expected {expected} in {active:?}"
            );
        }
        assert!(!active.iter().any(|p| p == "drizzle"));
        assert!(!active.iter().any(|p| p == "effect3"));

        assert!(resolve_active_packs(&root, &DocPacksMode::Off).is_empty());
        assert_eq!(
            resolve_active_packs(&root, &DocPacksMode::Explicit(vec!["effect3".into()])),
            vec!["effect3".to_owned()]
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn bm25_retrieval_hits_exact_breaking_api_cards() {
        let cases = [
            (
                "vitest3",
                "vi.hoisted vi.mock factory hoisting",
                "vi.hoisted",
            ),
            (
                "zod4",
                "z.treeifyError z.flattenError replacing format",
                "treeifyError",
            ),
            (
                "effect3",
                "Effect.gen yield generator no adapter",
                "Effect.gen",
            ),
            (
                "react19",
                "useActionState useFormStatus form child",
                "useActionState",
            ),
            (
                "nextjs16",
                "proxy.ts replaces middleware.ts NextRequest",
                "proxy.ts",
            ),
            (
                "threejs",
                "WebGPURenderer init TSL MeshStandardNodeMaterial",
                "WebGPURenderer",
            ),
            (
                "tailwind4",
                "@theme @custom-variant dark bg-linear-to-r",
                "CSS-first",
            ),
            (
                "drizzle",
                "pgTable extraConfig array uniqueIndex",
                "extraConfig",
            ),
            (
                "vite6",
                "import.meta.glob query raw defaultClientConditions",
                "resolve.conditions",
            ),
            ("shadcn", "cn cva VariantProps data-slot asChild", "cn()"),
        ];
        for (pack, query, expected_symbol_substr) in cases {
            let hits = search_packs(&[pack.to_owned()], query, 2);
            assert!(!hits.is_empty(), "expected hits for {pack}: {query}");
            assert_eq!(hits[0].index, pack);
            assert!(
                hits[0].symbol.contains(expected_symbol_substr),
                "pack {pack}: top hit symbol {:?} did not contain {:?}",
                hits[0].symbol,
                expected_symbol_substr
            );
            assert!(
                prefetch_doc_pack(query, &[pack.to_owned()]).is_some(),
                "expected prefetch pack for {pack}"
            );
        }
    }

    #[test]
    fn unrelated_prompt_produces_no_prefetch_noise() {
        let packs = vec![
            "vitest3".to_owned(),
            "zod4".to_owned(),
            "threejs".to_owned(),
        ];
        assert!(prefetch_doc_pack("fix typo in changelog", &packs).is_none());
    }

    #[test]
    fn custom_pack_json_in_foundry_dir_loads_and_matches() {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).unwrap();
        let root = std::env::temp_dir().join(format!(
            "turnq-docpacks-custom-{}",
            u64::from_ne_bytes(rand)
        ));
        let packs_dir = root.join("foundry/packs");
        let repo = root.join("repo");
        fs::create_dir_all(&packs_dir).unwrap();
        fs::create_dir_all(&repo).unwrap();
        fs::write(
            repo.join("package.json"),
            r#"{"dependencies":{"acme-sdk":"^2.0.0"}}"#,
        )
        .unwrap();
        let custom = DocPack {
            name: "acme-sdk".into(),
            title: "Acme SDK v2".into(),
            version: "2.0".into(),
            packages: vec!["acme-sdk".into()],
            files: vec![],
            chunks: vec![card(
                "acme-sdk",
                "createAcmeClient v2 authToken",
                "In acme-sdk v2, createAcmeClient({ authToken }) replaces initAcme(apiKey).",
            )],
        };
        fs::write(
            packs_dir.join("acme-sdk.json"),
            serde_json::to_string_pretty(&custom).unwrap(),
        )
        .unwrap();

        let prev = std::env::var_os("TURNQ_FOUNDRY_DIR");
        std::env::set_var("TURNQ_FOUNDRY_DIR", root.join("foundry"));
        let active = resolve_active_packs(&repo, &DocPacksMode::Auto);
        assert!(active.contains(&"acme-sdk".to_owned()), "active={active:?}");
        let hits = search_packs(&active, "createAcmeClient authToken", 2);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].index, "acme-sdk");
        match prev {
            Some(v) => std::env::set_var("TURNQ_FOUNDRY_DIR", v),
            None => std::env::remove_var("TURNQ_FOUNDRY_DIR"),
        }
        let _ = fs::remove_dir_all(&root);
    }
}
