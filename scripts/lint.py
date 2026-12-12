#!/usr/bin/env python3
"""Checks C++, CMake, Python, TypeScript/JavaScript, and Markdown files against STYLE.md and AGENTS.md.

Mechanical findings exit 1; `--review` also prints judgment checks without failing; `--report` prints per-file C++ assertion density; `--clang-tidy <build-dir>` runs clang-tidy against a compilation database.

Tags:
- `FN-size`: a function or method body longer than `CONFIG['max_function_lines']`.
- `REC-Bound`: a self-recursive function without `// bounded: <bound>` above its definition.
- `ASSERT-Message`: an `assert` or `NAB_ASSERT` missing a reason string.
- `ASSERT-Compound`: an assertion joining separate clauses with `&&`.
- `ASSERT-Prefix`: an assertion message opening with a redundant `"name: "` prefix.
- `NAME-Validate`: a function named `validate` rather than `validate_invariants`.
- `NAME-Cryptic`: a function parameter abbreviation from `CRYPTIC_NAMES`.
- `PARAM-Bool`: an internal function taking a `bool` flag parameter instead of a named enum.
- `PARAM-Out`: an internal function returning a result through a non-const `out_*` parameter.
- `MEMBER-Private`: a `private` or `protected` section or member modifier.
- `TUPLE-Unnamed`: an unnamed `std::tuple` or `std::get<N>` in C++ code.
- `IF-Packed`: nested control flow or a `case` arm and its `return`/`break` packed onto one line.
- `SWITCH-Sutter`: a non-returning C/C++ `switch` arm missing Sutter-style `break; case ...:` / `break; default:` or using a trailing `break;`.
- `TERN-Compound`: a nested ternary or a ternary whose condition joins clauses.
- `INDENT-Spaces`: a line indented with spaces rather than tabs.
- `USING-Namespace`: a `using namespace` directive.
- `INCLUDE-Duplicate`: a duplicate `#include` in the same file.
- `TODO-Comment`: a `TODO`, `FIXME`, `HACK`, or `XXX` comment.
- `CMT-Words` / `CMT-Block`: a free-standing comment exceeding `CONFIG['max_comment_words']` words.
- `CMT-Sentence`: a comment line holding more than one sentence.
- `CMAKE-Command`: a CMake command written in upper case or with a space before `(`.
- `PY-Doc` / `PY-Import` / `PY-Order`: Python docstring, import style, and bottom-up ordering checks.
- `MD-Sentence` / `MD-Wrap`: Markdown one-sentence-per-line and no-hard-wrap checks.

`--review` also prints, without failing:
- `REVIEW-Rhythm`: missing blank line after preconditions or before postconditions.
- `REVIEW-Placeholder`: an assert message saying only that something is valid or as expected.

Usage: python3 scripts/lint.py [--report] [--review] [--clang-tidy BUILD_DIR...] [file...]
"""
import ast
import collections
import concurrent.futures
import fnmatch
import glob
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tokenize


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONFIG = {
	'sources': [
		'harness/include/nab/*.h',
		'harness/include/nab/tests/*.h',
		'harness/src/*.h',
		'harness/src/*.cpp',
		'harness/tests/*.cpp',
		'backends/common/*.h',
		'backends/common/*.cpp',
		'backends/noapi/*.h',
		'backends/noapi/*.cpp',
		'backends/noapi-vulkan/*.h',
		'backends/noapi-vulkan/*.cpp',
		'backends/noapi-webgpu/*.h',
		'backends/noapi-webgpu/*.cpp',
		'backends/vulkan/*.h',
		'backends/vulkan/*.cpp',
		'backends/webgpu-dawn/*.h',
		'backends/webgpu-dawn/*.cpp',
		'backends/lightweightvk/*.h',
		'backends/lightweightvk/*.cpp',
		'backends/nographicsapi/*.h',
		'backends/nographicsapi/*.cpp',
	],
	'exclude': [
		'harness/include/nab/assert.h',
	],
	'python': [
		'assets/fetch.py',
		'scripts/*.py',
		'web/fetch_chrome.py',
		'web/run.py',
	],
	'typescript': [
		'web/src/**/*.ts',
		'web/build.mjs',
	],
	'cmake': [
		'CMakeLists.txt',
		'cmake/*.cmake',
		'harness/CMakeLists.txt',
		'backends/*/CMakeLists.txt',
		'backends/noapi/tests.cmake',
	],
	'markdown': [
		'STYLE.md',
		'AGENTS.md',
		'roadmap.md',
		'pilot-2a.md',
		'web/README.md',
	],
	'max_function_lines': 70,
	'max_comment_words': 25,
	# Names permitted by external APIs, math conventions, or standard protocols.
	'allowed_names': {
		'ptr', 'gpu', 'vk', 'wgpu', 'spv', 'wgsl', 'ir', 'uv', 'mip', 'id',
		'i', 'j', 'k', 'x', 'y', 'z', 'r', 'g', 'b', 'a', 'ok', 'op', 'lo', 'hi',
		'operator', 'begin', 'end', 'data', 'size', 'size_bytes', 'empty',
		'value_or', 'dismiss', 'ns', 'ms', 'mb', 'kb', 'gb', 'px', 'rgba',
		'ao', 'hdr', 'srgb', 'bc', 'etc', 'astc', 'ktx', 'png', 'json', 'csv',
	},
}

CRYPTIC_NAMES = {
	'cmd': 'command_buffer',
	'desc': 'descriptor',
	'mem': 'memory',
	'src': 'source',
	'dst': 'destination',
	'dest': 'destination',
	'ctx': 'context',
	'mgr': 'manager',
	'diag': 'diagnostic',
	'fn': 'function or step',
	'tok': 'token',
	'loc': 'location',
	'buf': 'buffer',
	'len': 'length',
	'idx': 'index',
	'tmp': 'a descriptive name',
	'cnt': 'count',
	'msg': 'message',
	'caps': 'capabilities',
	'reg': 'registry',
	'def': 'defaults',
	'args': 'arguments',
	'dim': 'dimensions',
	'sema': 'semaphore',
	'inst': 'instance',
	'phys': 'physical_device',
	'dev': 'device',
	'opts': 'options',
	'cfg': 'config',
	'tex': 'texture',
	'str': 'text',
}

CONTROL_KEYWORDS = {
	'if', 'else', 'for', 'while', 'switch', 'case', 'default', 'return', 'catch', 'try', 'do',
	'struct', 'class', 'enum', 'union', 'namespace', 'template', 'requires', 'sizeof', 'alignof',
	'decltype', 'static_assert', 'assert', 'NAB_ASSERT', 'NAB_DEFER', 'VK_CHECK',
}

TS_CONTROL_KEYWORDS = {
	'if', 'else', 'for', 'while', 'switch', 'case', 'default', 'return', 'catch', 'try', 'do',
	'class', 'interface', 'type', 'enum', 'namespace', 'new', 'throw', 'typeof', 'instanceof',
	'function', 'async', 'await', 'const', 'let', 'var', 'import', 'export', 'from', 'of', 'in',
}


def matches_any(relative_path, patterns):
	"""Reports whether relative_path matches any glob pattern in patterns."""
	return any(fnmatch.fnmatch(relative_path, pattern) for pattern in patterns)


def expand_globs(patterns):
	"""Expands repository-relative glob patterns into sorted unique relative paths."""
	collected = set()
	for pattern in patterns:
		for path in glob.glob(os.path.join(ROOT, pattern), recursive=True):
			if os.path.isfile(path):
				relative = os.path.relpath(path, ROOT).replace('\\', '/')
				if not matches_any(relative, CONFIG['exclude']):
					collected.add(relative)
	return sorted(collected)


def strip_raw_and_block_comments(lines):
	"""Returns per-line C++ code strings with raw strings and block comments masked out."""
	masked = []
	in_raw = False
	raw_end = ''
	in_block = False
	for line in lines:
		out = []
		pos = 0
		length = len(line)
		while pos < length:
			if in_raw:
				end = line.find(raw_end, pos)
				if end == -1:
					pos = length
				else:
					in_raw = False
					pos = end + len(raw_end)
				continue
			if in_block:
				end = line.find('*/', pos)
				if end == -1:
					pos = length
				else:
					in_block = False
					pos = end + 2
				continue
			if line.startswith('//', pos):
				out.append(line[pos:])
				break
			if line.startswith('/*', pos):
				end = line.find('*/', pos + 2)
				if end == -1:
					in_block = True
					break
				pos = end + 2
				continue
			if line[pos] == 'R' and pos + 1 < length and line[pos + 1] == '"':
				raw_match = re.match(r'R"([A-Za-z0-9_]*)\(', line[pos:])
				if raw_match:
					delimiter = ')' + raw_match.group(1) + '"'
					out.append('""')
					rest_pos = pos + raw_match.end()
					end = line.find(delimiter, rest_pos)
					if end == -1:
						in_raw = True
						raw_end = delimiter
						break
					pos = end + len(delimiter)
					continue
			if line[pos] in ('"', "'"):
				quote = line[pos]
				start = pos
				pos += 1
				while pos < length:
					if line[pos] == '\\':
						pos += 2
						continue
					if line[pos] == quote:
						pos += 1
						break
					pos += 1
				out.append(line[start:pos])
				continue
			out.append(line[pos])
			pos += 1
		masked.append(''.join(out))
	return masked


def strip_ts_block_comments_and_templates(lines):
	"""Returns per-line TypeScript strings with block comments and template literals masked out."""
	masked = []
	in_block = False
	in_template = False
	for line in lines:
		out = []
		pos = 0
		length = len(line)
		while pos < length:
			if in_block:
				end = line.find('*/', pos)
				if end == -1:
					pos = length
				else:
					in_block = False
					pos = end + 2
				continue
			if in_template:
				ch = line[pos]
				if ch == '\\':
					pos += 2
					continue
				if ch == '`':
					in_template = False
				pos += 1
				continue
			if line.startswith('//', pos):
				out.append(line[pos:])
				break
			if line.startswith('/*', pos):
				end = line.find('*/', pos + 2)
				if end == -1:
					in_block = True
					break
				pos = end + 2
				continue
			if line[pos] == '`':
				in_template = True
				out.append('""')
				pos += 1
				continue
			if line[pos] in ('"', "'"):
				quote = line[pos]
				start = pos
				pos += 1
				while pos < length:
					if line[pos] == '\\':
						pos += 2
						continue
					if line[pos] == quote:
						pos += 1
						break
					pos += 1
				out.append(line[start:pos])
				continue
			out.append(line[pos])
			pos += 1
		masked.append(''.join(out))
	return masked


def _strip_code_line(code_line, mask_literals):
	"""Scans code_line left-to-right, stripping trailing `//` comments and optionally masking string/char literals."""
	out = []
	pos = 0
	length = len(code_line)
	while pos < length:
		ch = code_line[pos]
		if ch == '"':
			start = pos
			pos += 1
			while pos < length:
				if code_line[pos] == '\\':
					pos += 2
					continue
				if code_line[pos] == '"':
					pos += 1
					break
				pos += 1
			out.append('""' if mask_literals else code_line[start:pos])
			continue
		if ch == "'" and (pos == 0 or not (code_line[pos - 1].isalnum() or code_line[pos - 1] == '_')):
			start = pos
			pos += 1
			while pos < length:
				if code_line[pos] == '\\':
					pos += 2
					continue
				if code_line[pos] == "'":
					pos += 1
					break
				pos += 1
			out.append("''" if mask_literals else code_line[start:pos])
			continue
		if code_line.startswith('//', pos):
			break
		out.append(ch)
		pos += 1
	return ''.join(out)


def strip_line_comment(code_line):
	"""Removes any trailing `//` comment outside string and character literals while keeping literals intact."""
	return _strip_code_line(code_line, False)


def strip_strings_and_line_comment(code_line):
	"""Removes string/char literals and trailing `//` comments from a single code line."""
	return _strip_code_line(code_line, True)


def count_words(comment_text):
	"""Counts words in a comment, treating backticked code spans as one word."""
	collapsed = re.sub(r'`[^`]+`', 'CODE', comment_text)
	return len(collapsed.split())


def match_function_header(header_text):
	"""Extracts (name, params) from a flattened C++ function, method, or constructor header ending in `{`."""
	body = header_text.rstrip()
	if not body.endswith('{'):
		return None
	# Skip lambdas and brace-initialized variable declarations.
	if re.search(r'(?:^|[^=!<>])=\s*(?:\[|[^;{]*\{$)', body) and not re.search(r'\boperator\s*=', body):
		return None
	inner = body[:-1].rstrip()
	# Strip constructor member initializer lists (`) : member(...), ...`) before matching the closing `)`.
	paren_depth = 0
	brace_depth = 0
	last_param_close = -1
	for index, ch in enumerate(inner):
		if ch == '(':
			paren_depth += 1
		elif ch == ')':
			paren_depth -= 1
			if paren_depth == 0 and brace_depth == 0:
				tail = inner[index + 1:].lstrip()
				if not tail or re.match(r'^(?:const|noexcept|override|final|->|:)\b|^(?:->|:)', tail):
					last_param_close = index
					break
		elif ch == '{':
			brace_depth += 1
		elif ch == '}':
			brace_depth -= 1
	if last_param_close <= 0:
		return None
	prefix = inner[:last_param_close + 1]
	depth = 0
	open_index = -1
	for index in range(len(prefix) - 1, -1, -1):
		if prefix[index] == ')':
			depth += 1
		elif prefix[index] == '(':
			depth -= 1
			if depth == 0:
				open_index = index
				break
	if open_index <= 0:
		return None
	before_params = prefix[:open_index].rstrip()
	if before_params.endswith(']'):
		return None
	name_match = re.search(r'(~?[A-Za-z_]\w*)\s*$', before_params)
	if not name_match:
		return None
	return name_match.group(1), prefix[open_index + 1:-1]


def extract_functions(lines, masked_lines):
	"""Extracts top-level, namespace-level, and struct/class member function spans from C++ lines."""
	functions = []
	depth = 0
	container_depths = []
	current = None
	pending_header = []
	pending_header_start = None
	for index, (raw_line, masked_line) in enumerate(zip(lines, masked_lines), 1):
		code = strip_strings_and_line_comment(masked_line)
		stripped = code.strip()
		if current is None:
			is_container = bool(
				re.match(r'^namespace\b', stripped)
				or re.match(r'^extern\s+"C"\s*\{', strip_line_comment(masked_line).strip())
				or re.match(r'^(?:template\s*<[^>]*>\s*)?(?:struct|class)\s+[A-Za-z_]\w*', stripped)
			)
			if is_container and '{' in stripped and not stripped.endswith(';'):
				container_depths.append(depth)
				pending_header = []
				pending_header_start = None
			elif stripped and not stripped.startswith('#'):
				if '(' in stripped and not stripped.endswith(';') and not re.match(r'^(?:if|for|while|switch|else|catch|struct|class|enum|union|namespace|typedef|using|return)\b', stripped):
					if '{' in stripped and stripped.rstrip().endswith('{'):
						header_text = ' '.join(pending_header + [stripped])
						header_start = pending_header_start or index
						pending_header = []
						pending_header_start = None
						parsed = match_function_header(header_text)
						if parsed and parsed[0] not in CONTROL_KEYWORDS and depth == len(container_depths):
							current = {
								'name': parsed[0],
								'params': parsed[1],
								'start': index,
								'header_start': header_start,
								'depth': depth,
								'header': header_text,
								'lines': [],
							}
					elif not stripped.endswith('{'):
						if pending_header_start is None:
							pending_header_start = index
						pending_header.append(stripped)
				elif pending_header and (stripped.startswith((')', '{', ':')) or stripped.rstrip().endswith('{')):
					header_text = ' '.join(pending_header + [stripped])
					if stripped.rstrip().endswith('{'):
						header_start = pending_header_start or index
						pending_header = []
						pending_header_start = None
						parsed = match_function_header(header_text)
						if parsed and parsed[0] not in CONTROL_KEYWORDS and depth == len(container_depths):
							current = {
								'name': parsed[0],
								'params': parsed[1],
								'start': index,
								'header_start': header_start,
								'depth': depth,
								'header': header_text,
								'lines': [],
							}
					else:
						pending_header.append(stripped)
				elif pending_header or stripped.endswith((')', ',', '>')) or stripped.startswith(('template', '[[nodiscard]]', 'static', 'inline', 'virtual', 'explicit')):
					if not stripped.endswith(';'):
						if pending_header_start is None:
							pending_header_start = index
						pending_header.append(stripped)
					else:
						pending_header = []
						pending_header_start = None
				else:
					pending_header = []
					pending_header_start = None
			elif not stripped:
				pending_header = []
				pending_header_start = None
		else:
			current['lines'].append((index, raw_line, masked_line))
		open_count = code.count('{')
		close_count = code.count('}')
		depth += open_count - close_count
		while container_depths and depth <= container_depths[-1]:
			container_depths.pop()
		if current is not None and depth <= current['depth']:
			current['end'] = index
			functions.append(current)
			current = None
	return functions


def check_nab_assert(relative_path, line_number, arguments, findings, review_findings):
	"""Checks a single or multi-line NAB_ASSERT argument list for message, compound clause, and prefix rules."""
	msg_match = re.search(r',\s*"([^"]*)"\s*$', arguments)
	if not msg_match or not msg_match.group(1).strip():
		findings.append(f'{relative_path}:{line_number}: ASSERT-Message: assertion needs a short explanatory message')
		return
	condition = arguments[:msg_match.start()]
	message = msg_match.group(1)
	if '&&' in condition:
		findings.append(f'{relative_path}:{line_number}: ASSERT-Compound: split compound && assertion into separate checks')
	if re.match(r'^[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*\s*:', message):
		findings.append(f'{relative_path}:{line_number}: ASSERT-Prefix: omit redundant function prefix in assert message')
	if re.match(r'^(?:valid|ok|must be valid|expected|as expected)$', message.strip().lower()):
		review_findings.append(f'{relative_path}:{line_number}: REVIEW-Placeholder: assert message "{message}" is too generic')


def check_sutter_switches(relative_path, masked_lines, findings):
	"""Enforces Sutter-style `break; case ...:` switches in C and C++ files."""
	depth = 0
	pending_switch = False
	switch_stack = []
	for line_number, masked_line in enumerate(masked_lines, 1):
		code = strip_strings_and_line_comment(masked_line)
		stripped = code.strip()
		if re.search(r'\bswitch\s*\(', stripped):
			pending_switch = True
		if pending_switch and '{' in stripped:
			switch_stack.append({'depth': depth, 'lines': []})
			pending_switch = False
		elif switch_stack:
			switch_stack[-1]['lines'].append((line_number, depth, stripped))
		depth += code.count('{') - code.count('}')
		while switch_stack and depth <= switch_stack[-1]['depth']:
			block = switch_stack.pop()
			body_depth = block['depth'] + 1
			loop_depths = []
			pending_loop = False
			has_switch_break = False
			arms = []
			current_arm = None
			standalone_breaks = []
			prev_nonempty_kind = None
			for ln, line_depth, text in block['lines']:
				if not text or text.startswith('#'):
					continue
				if line_depth == body_depth and text == '}':
					continue
				while loop_depths and line_depth <= loop_depths[-1]:
					loop_depths.pop()
				in_loop = bool(loop_depths) or pending_loop
				is_loop_header = bool(re.match(r'^(?:for|while|do)\b', text))
				if is_loop_header:
					if '{' in text:
						loop_depths.append(line_depth)
					elif not text.endswith(';'):
						pending_loop = True
					else:
						in_loop = True
				elif pending_loop:
					if '{' in text:
						loop_depths.append(line_depth)
					pending_loop = False
				sutter_match = re.match(r'^break\s*;\s*(?:case\b(?:[^:]|::)+:|default\s*:)(.*)$', text) if line_depth == body_depth else None
				plain_match = re.match(r'^(?:case\b(?:[^:]|::)+:|default\s*:)(.*)$', text) if line_depth == body_depth and not sutter_match else None
				if sutter_match or plain_match:
					is_sutter = bool(sutter_match)
					is_plain = bool(plain_match)
					is_grouped = is_plain and prev_nonempty_kind == 'empty_case'
					is_fallthrough = is_plain and prev_nonempty_kind == 'fallthrough'
					if is_sutter:
						has_switch_break = True
					after_label = (sutter_match or plain_match).group(1).strip()
					has_body = bool(after_label and after_label != '{')
					arm = {
						'line': ln,
						'sutter': is_sutter,
						'grouped': is_grouped,
						'fallthrough': is_fallthrough,
						'exits': bool(re.search(r'\b(?:return|throw|co_return)\b', after_label)),
					}
					arms.append(arm)
					current_arm = arm
					prev_nonempty_kind = 'body' if has_body else 'empty_case'
					continue
				if current_arm is not None:
					if not in_loop and re.search(r'\bbreak\s*;', text):
						has_switch_break = True
						standalone_breaks.append(ln)
					if re.search(r'\b(?:return|throw|co_return|unreachable)\b', text):
						current_arm['exits'] = True
				if re.match(r'^\[\[\s*fallthrough\s*\]\]\s*;$', text):
					prev_nonempty_kind = 'fallthrough'
				else:
					prev_nonempty_kind = 'body'
			if not arms:
				continue
			for idx in range(len(arms) - 2, -1, -1):
				if arms[idx + 1]['grouped'] and arms[idx + 1]['exits']:
					arms[idx]['exits'] = True
			all_arms_exit = all(arm['exits'] or arm['grouped'] for arm in arms)
			if not has_switch_break and all_arms_exit:
				continue
			for ln in standalone_breaks:
				findings.append(f'{relative_path}:{ln}: SWITCH-Sutter: place `break;` before `case`/`default` (`break; case ...:`) instead of a trailing `break;`')
			for arm in arms:
				if not arm['sutter'] and not arm['grouped'] and not arm['fallthrough']:
					findings.append(f'{relative_path}:{arm["line"]}: SWITCH-Sutter: prefix switch arm with `break; case ...:` or `break; default:` (or `[[fallthrough]];` if intentional)')


def check_c_cpp_file(relative_path, findings, review_findings, stats):
	"""Runs mechanical and review checks on a C or C++ source or header file."""
	text = open(os.path.join(ROOT, relative_path), encoding='utf-8').read()
	lines = text.split('\n')
	masked = strip_raw_and_block_comments(lines)
	is_header = relative_path.endswith(('.h', '.hpp'))

	seen_includes = set()
	comment_block_start = None
	comment_block_words = 0
	pending_assert_line = None
	pending_assert_parts = []

	def flush_comment_block():
		nonlocal comment_block_start, comment_block_words
		if comment_block_start is not None and comment_block_words > CONFIG['max_comment_words']:
			findings.append(f'{relative_path}:{comment_block_start}: CMT-Block: free-standing comment block has {comment_block_words} words (limit {CONFIG["max_comment_words"]})')
		comment_block_start = None
		comment_block_words = 0

	for line_number, (raw_line, masked_line) in enumerate(zip(lines, masked), 1):
		if raw_line and raw_line[0] == ' ' and not raw_line.lstrip().startswith('*'):
			findings.append(f'{relative_path}:{line_number}: INDENT-Spaces: indent with tabs rather than spaces')

		code = strip_strings_and_line_comment(masked_line)
		stripped = code.strip()

		include_match = re.match(r'^\s*#\s*include\s*([<"][^>"]+[>"])', masked_line)
		if include_match:
			header_name = include_match.group(1)
			if header_name in seen_includes:
				findings.append(f'{relative_path}:{line_number}: INCLUDE-Duplicate: duplicate include {header_name}')
			seen_includes.add(header_name)

		if re.search(r'\busing\s+namespace\b', code):
			findings.append(f'{relative_path}:{line_number}: USING-Namespace: qualify names instead of using namespace')

		if re.search(r'\bstd::(?:tuple\s*<|get\s*<\s*\d+\s*>)', code):
			findings.append(f'{relative_path}:{line_number}: TUPLE-Unnamed: replace std::tuple / std::get<N> with a named struct')

		if re.match(r'^\s*(?:private|protected)\s*:', code):
			findings.append(f'{relative_path}:{line_number}: MEMBER-Private: data structs should not use private or protected sections')

		if re.search(r'//.*\b(?:TODO|FIXME|HACK|XXX)\b', masked_line):
			findings.append(f'{relative_path}:{line_number}: TODO-Comment: resolve or remove TODO/FIXME comment')

		if re.search(r'\bif\s*\([^)]*\)\s*(?:if|for|while)\s*\(', code) or re.search(r'\belse\s+(?:for|while)\s*\(', code):
			findings.append(f'{relative_path}:{line_number}: IF-Packed: unpack nested control flow onto separate lines')
		if re.search(r'\bcase\b[^:]*:.*\b(?:return|break)\b', code):
			findings.append(f'{relative_path}:{line_number}: IF-Packed: put case body on the line after the label')

		if '?' in code and ':' in code and not stripped.startswith('#'):
			before_question = code.split('?', 1)[0]
			if code.count('?') > 1 or '&&' in before_question or '||' in before_question:
				findings.append(f'{relative_path}:{line_number}: TERN-Compound: unpack nested or compound ternary into named const intermediates')

		comment_match = re.match(r'^\s*//(?!(/|-|=))(.*)$', masked_line)
		if comment_match:
			comment_text = comment_match.group(2).strip()
			if not comment_text.startswith(('bounded:', 'wrapper:', 'clang-format ')):
				words = count_words(comment_text)
				if words > CONFIG['max_comment_words']:
					findings.append(f'{relative_path}:{line_number}: CMT-Words: comment line has {words} words (limit {CONFIG["max_comment_words"]})')
				if re.search(r'[.!?]\s+[A-Z`]', comment_text):
					findings.append(f'{relative_path}:{line_number}: CMT-Sentence: put each sentence of a comment on its own line')
				if comment_block_start is None:
					comment_block_start = line_number
				comment_block_words += words
			else:
				flush_comment_block()
		else:
			flush_comment_block()

		if not stripped.startswith('#'):
			if re.search(r'\bassert\s*\(', code):
				findings.append(f'{relative_path}:{line_number}: ASSERT-Message: use NAB_ASSERT(condition, "reason") instead of raw assert')
			line_without_comment = strip_line_comment(masked_line).strip()
			if pending_assert_line is not None:
				pending_assert_parts.append(line_without_comment)
				joined = ' '.join(pending_assert_parts)
				full_match = re.search(r'\bNAB_ASSERT\s*\((.*)\)\s*;', joined)
				if full_match:
					check_nab_assert(relative_path, pending_assert_line, full_match.group(1), findings, review_findings)
					pending_assert_line = None
					pending_assert_parts = []
			else:
				nab_assert_match = re.search(r'\bNAB_ASSERT\s*\((.*)\)\s*;', line_without_comment)
				if nab_assert_match:
					check_nab_assert(relative_path, line_number, nab_assert_match.group(1), findings, review_findings)
				elif re.search(r'\bNAB_ASSERT\s*\(', code):
					pending_assert_line = line_number
					pending_assert_parts = [line_without_comment]

	flush_comment_block()
	check_sutter_switches(relative_path, masked, findings)

	functions = extract_functions(lines, masked)
	module_asserts = 0
	module_functions = 0
	for function in functions:
		name = function['name']
		length = function['end'] - function['start'] + 1
		module_functions += 1
		if length > CONFIG['max_function_lines']:
			findings.append(f'{relative_path}:{function["start"]}: FN-size: {name} is {length} lines (limit {CONFIG["max_function_lines"]})')
		if name == 'validate':
			findings.append(f'{relative_path}:{function["start"]}: NAME-Validate: rename validate to validate_invariants')

		params = function.get('params', '')
		header_line = function.get('header_start', function['start'])
		above_line = lines[header_line - 2].strip() if header_line >= 2 else ''
		if params:
			if re.search(r'\bbool\b', params) and not above_line.startswith('// wrapper:'):
				findings.append(f'{relative_path}:{function["start"]}: PARAM-Bool: function {name} takes a bool flag; use a named enum')
			if re.search(r'\bout_\w+\b', params):
				findings.append(f'{relative_path}:{function["start"]}: PARAM-Out: function {name} uses an out parameter; return a value or struct')
			for token in re.findall(r'\b([a-z][a-z0-9_]*)\b', params):
				if token in CRYPTIC_NAMES and token not in CONFIG['allowed_names']:
					findings.append(f'{relative_path}:{function["start"]}: NAME-Cryptic: parameter `{token}` in {name}; prefer `{CRYPTIC_NAMES[token]}`')

		body_code = '\n'.join(strip_strings_and_line_comment(masked_line) for _, _, masked_line in function['lines'])
		assert_count = len(re.findall(r'\b(?:NAB_ASSERT|assert)\s*\(', body_code))
		module_asserts += assert_count
		if not is_header and not name.startswith('~') and re.search(r'(?<![.>:])\b' + re.escape(name) + r'\s*\(', body_code):
			if not above_line.startswith('// bounded:'):
				findings.append(f'{relative_path}:{function["start"]}: REC-Bound: recursive function {name} lacks `// bounded: <limit>` comment')

		body_lines = [raw_line.strip() for _, raw_line, _ in function['lines']]
		if assert_count > 0 and body_lines and name != 'validate_invariants':
			first_assert = next((index for index, content in enumerate(body_lines) if content.startswith('NAB_ASSERT(')), None)
			if first_assert == 0:
				end_pre = first_assert
				in_multiline_assert = False
				while end_pre < len(body_lines):
					current_line = body_lines[end_pre]
					if in_multiline_assert:
						end_pre += 1
						if current_line.endswith(');'):
							in_multiline_assert = False
						continue
					if current_line.startswith('NAB_ASSERT('):
						end_pre += 1
						if not current_line.endswith(');'):
							in_multiline_assert = True
						continue
					if re.match(r'^(?:[A-Za-z_]\w*::)*validate_invariants\s*\(', current_line):
						end_pre += 1
						continue
					break
				if end_pre < len(body_lines) and body_lines[end_pre] not in ('', '}'):
					review_findings.append(f'{relative_path}:{function["start"] + end_pre + 1}: REVIEW-Rhythm: add a blank line after preconditions in {name}')

	if not is_header:
		stats[relative_path] = (module_asserts, module_functions)


def extract_ts_functions(lines, masked_lines):
	"""Extracts top-level function declarations and class methods from TypeScript/JavaScript lines."""
	functions = []
	depth = 0
	class_depths = []
	current = None
	pending_header = []
	pending_header_start = None
	for index, (raw_line, masked_line) in enumerate(zip(lines, masked_lines), 1):
		code = strip_strings_and_line_comment(masked_line)
		stripped = code.strip()
		if current is None:
			if re.match(r'^(?:export\s+)?class\s+[A-Za-z_]\w*', stripped) and '{' in stripped:
				class_depths.append(depth)
				pending_header = []
				pending_header_start = None
			elif stripped:
				fn_match = re.match(r'^(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)\s*(?:<[^>]*>)?\s*\(', stripped)
				method_match = (
					depth == len(class_depths) and len(class_depths) > 0
					and re.match(r'^(?:async\s+)?([A-Za-z_]\w*)\s*(?:<[^>]*>)?\s*\(', stripped)
				)
				if fn_match or method_match:
					header_text = stripped
					header_start = index
					if stripped.rstrip().endswith('{'):
						name = fn_match.group(1) if fn_match else method_match.group(1)
						if name not in TS_CONTROL_KEYWORDS:
							open_paren = header_text.find('(')
							close_paren = header_text.rfind(')')
							params = header_text[open_paren + 1:close_paren] if open_paren != -1 and close_paren > open_paren else ''
							current = {'name': name, 'params': params, 'start': index, 'header_start': header_start, 'depth': depth, 'lines': []}
					else:
						pending_header = [stripped]
						pending_header_start = index
				elif pending_header:
					pending_header.append(stripped)
					if stripped.rstrip().endswith('{'):
						header_text = ' '.join(pending_header)
						header_start = pending_header_start or index
						pending_header = []
						pending_header_start = None
						m = re.match(r'^(?:export\s+)?(?:async\s+)?(?:function\s+)?([A-Za-z_]\w*)\s*(?:<[^>]*>)?\s*\(', header_text)
						if m and m.group(1) not in TS_CONTROL_KEYWORDS and depth == len(class_depths):
							open_paren = header_text.find('(')
							close_paren = header_text.rfind(')')
							params = header_text[open_paren + 1:close_paren] if open_paren != -1 and close_paren > open_paren else ''
							current = {'name': m.group(1), 'params': params, 'start': index, 'header_start': header_start, 'depth': depth, 'lines': []}
					elif stripped.endswith(';'):
						pending_header = []
						pending_header_start = None
		else:
			current['lines'].append((index, raw_line, masked_line))
		depth += code.count('{') - code.count('}')
		while class_depths and depth <= class_depths[-1]:
			class_depths.pop()
		if current is not None and depth <= current['depth']:
			current['end'] = index
			functions.append(current)
			current = None
	return functions


def check_ts_file(relative_path, findings):
	"""Runs mechanical STYLE.md checks on a TypeScript or JavaScript source file."""
	text = open(os.path.join(ROOT, relative_path), encoding='utf-8').read()
	lines = text.split('\n')
	masked = strip_ts_block_comments_and_templates(lines)
	comment_block_start = None
	comment_block_words = 0

	def flush_comment_block():
		nonlocal comment_block_start, comment_block_words
		if comment_block_start is not None and comment_block_words > CONFIG['max_comment_words']:
			findings.append(f'{relative_path}:{comment_block_start}: CMT-Block: free-standing comment block has {comment_block_words} words (limit {CONFIG["max_comment_words"]})')
		comment_block_start = None
		comment_block_words = 0

	for line_number, (raw_line, masked_line) in enumerate(zip(lines, masked), 1):
		if raw_line and raw_line[0] == ' ' and not raw_line.lstrip().startswith('*'):
			findings.append(f'{relative_path}:{line_number}: INDENT-Spaces: indent with tabs rather than spaces')

		code = strip_strings_and_line_comment(masked_line)
		if re.match(r'^\s*(?:private|protected)\s+', code):
			findings.append(f'{relative_path}:{line_number}: MEMBER-Private: avoid private or protected class members')
		if re.search(r'//.*\b(?:TODO|FIXME|HACK|XXX)\b', masked_line):
			findings.append(f'{relative_path}:{line_number}: TODO-Comment: resolve or remove TODO/FIXME comment')
		if re.search(r'\bif\s*\([^)]*\)\s*(?:if|for|while)\s*\(', code) or re.search(r'\belse\s+(?:for|while)\s*\(', code):
			findings.append(f'{relative_path}:{line_number}: IF-Packed: unpack nested control flow onto separate lines')
		if re.search(r'\bcase\b[^:]*:.*\b(?:return|break)\b', code):
			findings.append(f'{relative_path}:{line_number}: IF-Packed: put case body on the line after the label')

		# Ignore TypeScript optional properties (`prop?: Type`) when checking compound ternaries.
		ternary_code = re.sub(r'[A-Za-z_]\w*\s*\?\s*:', '', code)
		if '?' in ternary_code and ':' in ternary_code:
			before_question = ternary_code.split('?', 1)[0]
			if ternary_code.count('?') > 1 or '&&' in before_question or '||' in before_question:
				findings.append(f'{relative_path}:{line_number}: TERN-Compound: unpack nested or compound ternary into named const intermediates')

		comment_match = re.match(r'^\s*//(?!(/|-|=))(.*)$', masked_line)
		if comment_match:
			comment_text = comment_match.group(2).strip()
			if not comment_text.startswith(('bounded:', 'wrapper:', '@ts-')):
				words = count_words(comment_text)
				if words > CONFIG['max_comment_words']:
					findings.append(f'{relative_path}:{line_number}: CMT-Words: comment line has {words} words (limit {CONFIG["max_comment_words"]})')
				if re.search(r'[.!?]\s+[A-Z`]', comment_text):
					findings.append(f'{relative_path}:{line_number}: CMT-Sentence: put each sentence of a comment on its own line')
				if comment_block_start is None:
					comment_block_start = line_number
				comment_block_words += words
			else:
				flush_comment_block()
		else:
			flush_comment_block()

	flush_comment_block()

	for function in extract_ts_functions(lines, masked):
		name = function['name']
		length = function['end'] - function['start'] + 1
		if length > CONFIG['max_function_lines']:
			findings.append(f'{relative_path}:{function["start"]}: FN-size: {name} is {length} lines (limit {CONFIG["max_function_lines"]})')
		for param in function.get('params', '').split(','):
			param_name = param.strip().split(':')[0].split('=')[0].strip().lstrip('.').rstrip('?')
			if param_name in CRYPTIC_NAMES and param_name not in CONFIG['allowed_names']:
				findings.append(f'{relative_path}:{function["start"]}: NAME-Cryptic: parameter `{param_name}` in {name}; prefer `{CRYPTIC_NAMES[param_name]}`')


def check_cmake_file(relative_path, findings):
	"""Runs mechanical STYLE.md checks on a CMake file."""
	lines = open(os.path.join(ROOT, relative_path), encoding='utf-8').read().split('\n')
	comment_block_start = None
	comment_block_words = 0

	def flush_comment_block():
		nonlocal comment_block_start, comment_block_words
		if comment_block_start is not None and comment_block_words > CONFIG['max_comment_words']:
			findings.append(f'{relative_path}:{comment_block_start}: CMT-Block: free-standing comment block has {comment_block_words} words (limit {CONFIG["max_comment_words"]})')
		comment_block_start = None
		comment_block_words = 0

	for line_number, line in enumerate(lines, 1):
		if line and line[0] == ' ':
			findings.append(f'{relative_path}:{line_number}: INDENT-Spaces: indent with tabs rather than spaces')
		if re.search(r'#.*\b(?:TODO|FIXME|HACK|XXX)\b', line):
			findings.append(f'{relative_path}:{line_number}: TODO-Comment: resolve or remove TODO/FIXME comment')
		comment_match = re.match(r'^\s*#(?![-=])(.*)$', line)
		if comment_match:
			comment_text = comment_match.group(1).strip()
			if comment_text:
				words = count_words(comment_text)
				if words > CONFIG['max_comment_words']:
					findings.append(f'{relative_path}:{line_number}: CMT-Words: comment line has {words} words (limit {CONFIG["max_comment_words"]})')
				if re.search(r'[.!?]\s+[A-Z`]', comment_text):
					findings.append(f'{relative_path}:{line_number}: CMT-Sentence: put each sentence of a comment on its own line')
				if comment_block_start is None:
					comment_block_start = line_number
				comment_block_words += words
			else:
				flush_comment_block()
		else:
			flush_comment_block()
			command_match = re.match(r'^\t*([A-Za-z_][A-Za-z0-9_]*)(\s*)\(', line)
			if command_match:
				command_name, spacing = command_match.group(1), command_match.group(2)
				is_module_command = command_name.startswith(('FetchContent_', 'ExternalProject_', 'Check'))
				if (not is_module_command and command_name != command_name.lower()) or spacing:
					findings.append(f'{relative_path}:{line_number}: CMAKE-Command: write CMake command `{command_name}` in lower case with no space before `(`')

	flush_comment_block()


def check_python_file(relative_path, findings):
	"""Checks Python scripts for docstrings, import rules, tab indentation, TODOs, and bottom-up order."""
	source = open(os.path.join(ROOT, relative_path), encoding='utf-8').read()
	lines = source.split('\n')
	for line_number, line in enumerate(lines, 1):
		if line and line[0] == ' ':
			findings.append(f'{relative_path}:{line_number}: INDENT-Spaces: indent with tabs rather than spaces')
	for token in tokenize.generate_tokens(io.StringIO(source).readline):
		if token.type == tokenize.COMMENT and re.search(r'\b(?:TODO|FIXME|HACK|XXX)\b', token.string):
			findings.append(f'{relative_path}:{token.start[0]}: TODO-Comment: resolve or remove TODO/FIXME comment')
	tree = ast.parse(source, filename=relative_path)
	module_doc = ast.get_docstring(tree)
	if not module_doc:
		findings.append(f'{relative_path}:1: PY-Doc: missing module docstring')
	elif 'Usage:' not in module_doc:
		findings.append(f'{relative_path}:1: PY-Doc: script module docstring must include a Usage: line')
	top_functions = []
	for node in tree.body:
		if isinstance(node, ast.Import):
			if len(node.names) > 1:
				findings.append(f'{relative_path}:{node.lineno}: PY-Import: import one module per line')
			for alias in node.names:
				if alias.asname:
					findings.append(f'{relative_path}:{node.lineno}: PY-Import: do not alias imported module {alias.name}')
		elif isinstance(node, ast.ImportFrom) and node.module != '__future__':
			findings.append(f'{relative_path}:{node.lineno}: PY-Import: use `import module` instead of `from {node.module} import ...`')
		elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
			if not node.name.startswith('_') and not ast.get_docstring(node):
				findings.append(f'{relative_path}:{node.lineno}: PY-Doc: missing docstring on {node.name}')
			if isinstance(node, ast.FunctionDef):
				top_functions.append((node.lineno, node.name))
	if top_functions and top_functions[-1][1] != 'main':
		findings.append(f'{relative_path}:{top_functions[-1][0]}: PY-Order: script must end with main()')


def check_markdown_file(relative_path, findings):
	"""Checks Markdown files for one sentence per line and no hard-wrapped prose lines."""
	lines = open(os.path.join(ROOT, relative_path), encoding='utf-8').read().split('\n')
	in_fence = False
	for line_number, line in enumerate(lines, 1):
		stripped = line.strip()
		if stripped.startswith('```'):
			in_fence = not in_fence
			continue
		if in_fence or not stripped or stripped.startswith(('#', '|', '>')):
			continue
		prose = re.sub(r'^(?:\d+\.\s+|[-*]\s+)', '', stripped)
		prose_masked = re.sub(r'`[^`]+`', '`CODE`', prose)
		if re.search(r'[.!?]\s+[A-Z`]', prose_masked):
			findings.append(f'{relative_path}:{line_number}: MD-Sentence: put each sentence on its own line')
		if line_number > 1 and not stripped.startswith(('-', '*')) and not re.match(r'^\d+\.\s', stripped):
			previous = lines[line_number - 2].strip()
			if previous and not previous.startswith(('#', '|', '```', '>')) and previous[-1] not in '.!?:;"\')`':
				findings.append(f'{relative_path}:{line_number}: MD-Wrap: do not hard-wrap sentences across lines')


def normalize_cli_path(raw_path):
	"""Converts a CLI path (relative to cwd, relative to ROOT, or absolute) into a ROOT-relative POSIX path."""
	candidate = raw_path
	if not os.path.isabs(candidate):
		root_candidate = os.path.join(ROOT, candidate)
		candidate = root_candidate if os.path.exists(root_candidate) else os.path.abspath(candidate)
	return os.path.relpath(os.path.normpath(candidate), ROOT).replace('\\', '/')


def run_clang_tidy(build_directory, findings, only_files=None):
	"""Runs clang-tidy in parallel over own C++ translation units listed in build_directory/compile_commands.json."""
	clang_tidy = shutil.which('clang-tidy')
	if not clang_tidy:
		findings.append('clang-tidy: executable not found in PATH')
		return
	build_path = build_directory if os.path.isabs(build_directory) else os.path.join(ROOT, build_directory)
	database_path = os.path.join(build_path, 'compile_commands.json')
	if not os.path.exists(database_path):
		findings.append(f'{database_path}: missing compile_commands.json (configure with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON)')
		return
	entries = json.loads(open(database_path, encoding='utf-8').read())
	root_norm = os.path.normpath(ROOT)
	allowed_relative = set(only_files) if only_files else None
	own_files = []
	for entry in entries:
		source_file = os.path.normpath(entry['file'])
		try:
			relative = os.path.relpath(source_file, root_norm).replace('\\', '/')
		except ValueError:
			continue
		if relative.startswith('..'):
			continue
		parts = relative.split('/')
		if any(part in ('third_party', 'external', '_deps') or part.startswith('build') for part in parts):
			continue
		if allowed_relative is not None and relative not in allowed_relative:
			continue
		if not matches_any(relative, CONFIG['exclude']):
			own_files.append(source_file)

	unique_files = sorted(set(own_files))
	if not unique_files:
		return

	def check_one(source_file):
		result = subprocess.run(
			[clang_tidy, '-p', build_path, source_file],
			cwd=ROOT, capture_output=True, text=True,
		)
		local_findings = []
		matched_any = False
		for line in (result.stdout + '\n' + result.stderr).splitlines():
			if ': warning:' in line or ': error:' in line:
				local_findings.append(f'clang-tidy: {line}')
				matched_any = True
		if result.returncode != 0 and not matched_any:
			local_findings.append(f'clang-tidy: {source_file} exited with status {result.returncode}')
		return local_findings

	workers = min(len(unique_files), os.cpu_count() or 4)
	with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
		for local_findings in pool.map(check_one, unique_files):
			findings.extend(local_findings)


def main():
	"""CLI entry point for linting sources, reporting assert density, and optionally running clang-tidy."""
	arguments = sys.argv[1:]
	show_report = False
	show_review = False
	tidy_directories = []
	explicit_files = []
	index = 0
	while index < len(arguments):
		argument = arguments[index]
		if argument == '--report':
			show_report = True
		elif argument == '--review':
			show_review = True
		elif argument == '--clang-tidy':
			if index + 1 >= len(arguments):
				print('lint: --clang-tidy requires a build directory', file=sys.stderr)
				return 2
			tidy_directories.append(arguments[index + 1])
			index += 1
		elif argument.startswith('-'):
			print(f'lint: unknown option: {argument}', file=sys.stderr)
			return 2
		else:
			explicit_files.append(argument)
		index += 1

	findings = []
	review_findings = []
	stats = collections.OrderedDict()

	if explicit_files:
		normalized = [normalize_cli_path(path) for path in explicit_files]
		c_files = [path for path in normalized if path.endswith(('.c', '.h', '.cpp', '.hpp'))]
		py_files = [path for path in normalized if path.endswith('.py')]
		ts_files = [path for path in normalized if path.endswith(('.ts', '.mjs', '.js'))]
		cmake_files = [path for path in normalized if path.endswith(('.cmake', 'CMakeLists.txt'))]
		md_files = [path for path in normalized if path.endswith('.md')]
	else:
		c_files = expand_globs(CONFIG['sources'])
		py_files = expand_globs(CONFIG['python'])
		ts_files = expand_globs(CONFIG['typescript'])
		cmake_files = expand_globs(CONFIG['cmake'])
		md_files = expand_globs(CONFIG['markdown'])

	for path in c_files:
		check_c_cpp_file(path, findings, review_findings, stats)
	for path in py_files:
		check_python_file(path, findings)
	for path in ts_files:
		check_ts_file(path, findings)
	for path in cmake_files:
		check_cmake_file(path, findings)
	for path in md_files:
		check_markdown_file(path, findings)
	only_tidy = c_files if explicit_files else None
	for build_directory in tidy_directories:
		run_clang_tidy(build_directory, findings, only_files=only_tidy)

	for finding in findings:
		print(finding)
	if show_review:
		for finding in review_findings:
			print(finding)
	if show_report:
		total_asserts = 0
		total_functions = 0
		print('\nAssertion density report:')
		for path, (assert_count, function_count) in stats.items():
			ratio = assert_count / function_count if function_count else 0.0
			print(f'  {path:<44} {assert_count:4d} asserts / {function_count:3d} functions ({ratio:.2f}/fn)')
			total_asserts += assert_count
			total_functions += function_count
		overall = total_asserts / total_functions if total_functions else 0.0
		print(f'  {"TOTAL":<44} {total_asserts:4d} asserts / {total_functions:3d} functions ({overall:.2f}/fn)')

	if findings:
		print(f'\nlint: {len(findings)} findings')
		return 1
	return 0


if __name__ == '__main__':
	sys.exit(main())
