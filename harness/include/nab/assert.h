#pragma once

// Assertion and scoped cleanup primitives shared across the harness and every C++ backend.

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <utility>

// TigerStyle single-condition assertion with a required reason; parenthesizing avoids C's precedence bug.
#if defined(NAB_ENABLE_ASSERTS)
#define NAB_ASSERT(condition, message) \
	do { \
		if (!(condition)) { \
			std::fprintf(stderr, "%s:%d: assertion failed: %s (%s)\n", __FILE__, __LINE__, #condition, message); \
			std::abort(); \
		} \
	} while (false)
#elif defined(NDEBUG)
#define NAB_ASSERT(condition, message) ((void)sizeof(static_cast<bool>(condition)), (void)sizeof(message))
#else
#define NAB_ASSERT(condition, message) assert((condition) && (message))
#endif

// Scoped cleanup guard (the C++ spelling of `scope(exit)`); non-copyable and non-movable.
namespace nab::detail {
	template <typename Callback> struct ScopeExit {
		Callback callback;
		bool active = true;

		explicit ScopeExit(Callback initial_callback) : callback(std::move(initial_callback)) { }
		ScopeExit(const ScopeExit&) = delete;
		ScopeExit& operator=(const ScopeExit&) = delete;
		ScopeExit(ScopeExit&&) = delete;
		ScopeExit& operator=(ScopeExit&&) = delete;

		~ScopeExit() {
			if (active) callback();
		}

		void dismiss() noexcept { active = false; }
	};

	template <typename Callback> ScopeExit(Callback) -> ScopeExit<Callback>;
}

#define NAB_DEFER_CONCAT_INNER(first, second) first##second
#define NAB_DEFER_CONCAT(first, second) NAB_DEFER_CONCAT_INNER(first, second)
#ifdef __COUNTER__
#define NAB_DEFER(...) const nab::detail::ScopeExit NAB_DEFER_CONCAT(nab_defer_, __COUNTER__)([&]() { __VA_ARGS__; })
#else
#define NAB_DEFER(...) const nab::detail::ScopeExit NAB_DEFER_CONCAT(nab_defer_, __LINE__)([&]() { __VA_ARGS__; })
#endif
