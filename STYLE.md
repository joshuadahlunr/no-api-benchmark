# Style guide

These conventions apply to C++20/26, CMake, Python 3, TypeScript/JavaScript, Slang, and Markdown across `no-api-bench`.
Mechanical checks (naming, includes, assert messages and compound clauses, `private` members, `bool` and `out` parameters, unnamed tuples, packed conditionals, compound ternaries, tab indentation, 70-line functions, recursion bounds, comment formatting and length, Python docstrings and ordering, CMake formatting, and Markdown sentence wrapping) are enforced by `scripts/lint.py` and `.clang-tidy`; `scripts/lint.py --review` also lists, without failing, findings that need a reader's judgment.

## Interfaces and benchmark architecture

- Interfaces always side toward simple, typed, and readable; internal implementations may optimize for performance behind a clean boundary.
- Prefer plain-data structs operated on by free functions rather than classes with hidden state or implicit ownership; keep `Backend` and `Test` subclasses as transparent `struct` aggregates with no `private:` or `protected:` sections.
  Use member functions only for interface overrides (`Test`, `Backend`), operator overloads (`operator==`, `operator()`, `operator[]`), language protocol hooks (`begin`, `end`, `data`, `size`, `empty`), and scoped cleanup guards (`nab::detail::ScopeExit`) that cannot outlive their declaration.
- Release raw API handles explicitly with `NAB_DEFER(...)` (the C++ spelling of `scope(exit)`) on fallible multi-step creation paths so cleanup sits right beside acquisition.
- Never use unnamed `std::tuple` (or `std::get<N>`) in structs or return types; declare a small named struct so every field documents itself.
- Prefer named enums (`enum class` in C++, string unions or `enum` in TypeScript) over `bool` flag parameters so call sites read without looking up the callee.
- Do not return a result through an `out` parameter: return `std::expected<T, E>`, `std::optional<T>`, or a small value struct so the caller cannot read the value without checking status.
- Annotate fallible functions and factory helpers with `[[nodiscard]]`.
- Avoid one-line wrappers that only forward a call or reach into a field unless required by an interface boundary (`// wrapper: <reason>`).
- Keep all benchmarked backends at the same engineering standard and formatting rigor so cross-backend LOC and runtime comparisons stay fair.

## Includes, namespaces, and naming

- Keep `#include` directives deduplicated and sorted alphabetically within each group (matching header first, project headers, third-party headers, standard library headers).
- Never use `using namespace` anywhere; always qualify names explicitly (`nab::...`, `std::...`, `vkdev::...`, `wgpudev::...`).
- Name C++ types `PascalCase`, free functions, locals, parameters, and struct fields `snake_case`, and macros and `enum` enumerators `UPPER_SNAKE_CASE`.
- Name TypeScript/JavaScript types and interfaces `PascalCase`, functions, locals, parameters, and properties `camelCase`, and top-level compile-time constants `UPPER_SNAKE_CASE`.
- Make names document themselves:
  - Spell words out everywhere: no abbreviations (`command_buffer` not `cmd`, `descriptor` not `desc`, `memory` not `mem`, `source` not `src`, `destination` not `dst`, `context` not `ctx`, `buffer` not `buf`, `temporary` or a domain name not `tmp`, `defaults` not `def`, `arguments` not `args`, `dimensions` not `dim`, `semaphore` not `sema`, `config` not `cfg`, `texture` not `tex`, `device` not `dev`, `index` not `idx`, `count` not `cnt`, `message` not `msg`).
  - Use big-endian ordering with unit suffixes for internal quantities (`timeout_ns`, `chunk_size_bytes`, `heap_alignment_bytes`, `depth_max`) so related names cluster and align visually.
  - Name the effect or result, not the mechanism.
  - Keep loop indices (`i`, `j`, `k`) and math coordinates (`x`, `y`, `z`, `r`, `g`, `b`, `a`) short only in their natural scopes.
- In Python, import one module per line (`import os`) and call qualified (`os.path.join`) rather than using `from` (except `from __future__ import annotations`) or aliased imports; name functions and variables `snake_case` and classes `PascalCase`.
- In CMake, name options, cache variables, and directory-scope variables `NAB_UPPER_SNAKE_CASE`, functions `nab_snake_case`, targets `nab-kebab-case`, and locals `snake_case`; write commands in lower case with no space before `(`.

## Layout and readability

- Indent with tabs across C++, CMake, Python, TypeScript/JavaScript, and Slang.
- Format C++ sources and headers with `.clang-format` (WebKit style with K&R attached braces, indented namespaces, tab indentation, single-line preference for short constructs, and a 500-character column limit).
- Write non-returning C++ `switch` statements in Sutter style (`break; case ...:` / `break; default:`) wrapped in `// clang-format off` / `// clang-format on` so `clang-format` preserves the single-line prefix (`SWITCH-Sutter` in `scripts/lint.py`); use `[[fallthrough]];` for intentional fallthrough and group empty case labels directly beneath the arm's opening `break; case ...:`.
- Order every C++ implementation file **top-down** so a reader meets the public interface before internal machinery:
  1. Compact `static` helper forward-declaration block (only for file-local helpers called by the public functions below).
  2. Public functions and `Test`/`Backend` entry points in reader order: lifecycle (`create`, teardown), then core operations (`frame`, `drain`, `readback`), then queries and `validate_invariants`.
  3. File-local helpers below the public API under a `// --- helpers ---` banner.
- Never mark struct or class members `private` or `protected`; keep structs as transparent plain-data aggregates.
- Order fields of hot or array-stored structs by descending alignment to avoid wasted interior padding.
- Order Python scripts bottom-up, ending with `main`.
- Declare local variables `const` or `constexpr` whenever they are never modified.
- Avoid horizontal compression:
  - Do not pack nested `if` statements onto one line, pack `case` arms and their `return`/`break` onto one line, or declare multiple variables on one line.
  - Do not stack multi-condition or nested ternaries; prefer named `const` intermediates and early returns.
- Keep functions to 70 lines (`FN-size` in `scripts/lint.py`, `readability-function-size` in `.clang-tidy`): push `if`s up to the caller and push straight-line work and `for` loops down into helpers below.
- Replace long format or enum-mapping switches with `constexpr` lookup tables paired with `static_assert` on the table size.

## Safety, failure, and invariants

- Never drop the result of a call that can fail (Vulkan, WebGPU, LightweightVK, NoGraphicsAPI, `no-api`, or file I/O): check it, throw `Unsupported` for missing optional features, or throw `std::runtime_error` on unexpected errors, or discard explicitly with `(void)` when failure is impossible or harmless.
- Use `std::bit_cast<To>(from)` instead of C-style pointer or reference type-punning (`-Wstrict-aliasing`).
- Derive dependent limits from one named constant and `static_assert` or `NAB_ASSERT` the limit where values are accepted.
- Bound every recursion and polling loop with a named limit or termination check; mark recursive functions `// bounded: <bound>` above their definition (`REC-Bound`), and prefer an explicit worklist when it is no longer than recursion.
- Make contracts visible with `NAB_ASSERT(condition, "short reason")` in a three-part rhythm:
  1. Preconditions at the top, followed by a blank line.
  2. Uninterrupted body logic in the middle.
  3. A blank line, then postconditions and `validate_invariants(...)` checks, then `return`.
- `NAB_ASSERT` compiles out under `-DNDEBUG` by default so Release benchmarks pay zero overhead; configure with `-DNAB_ENABLE_ASSERTS=ON` to keep assertions active in Release verification runs.
- Name every invariant validator `validate_invariants` (never `validate`) taking `const T&`, and call it as a paired assertion at both write and read boundaries.
- Target TigerStyle assertion density (>= 1.5 assertions per function on average) covering both positive space (expected invariants) and negative space (forbidden states).
- Put one condition per `NAB_ASSERT` (`NAB_ASSERT(a, ...);` then `NAB_ASSERT(b, ...);`) so failures pinpoint the exact clause; omit redundant `"function_name: "` prefixes and tautologies.
- Enable per-target compiler warnings (`-Wall -Wextra -Wno-missing-field-initializers -Wshadow -Wstrict-aliasing` on GCC/Clang, `/W4` on MSVC) on all own harness and backend targets via `nab_enable_warnings`, never directory-wide so vendored dependencies are unaffected.

## Comments, documentation, and Markdown

- Keep free-standing `//` comments minimal and capped at 25 words; write full sentences starting with a capital letter and ending with a period (inline comments may be short unpunctuated phrases).
- Never leave commented-out code, `TODO`/`FIXME`/`HACK`/`XXX` notes, or change logs in comments.
- Give every Python module, public function, and public class a docstring; every runnable script's module docstring includes a `Usage:` line.
- Put each sentence of every comment, docstring, and Markdown file on its own line (a list item's or block quote's later sentences continuing under its marker), with a blank line between paragraphs; never hard-wrap a sentence.
