/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

/*
 * A test check that runs whatever NDEBUG is set to. A test that checks with
 * assert() compiles to nothing under -Db_ndebug=true, together with every
 * call made inside the assert(), and then passes without testing anything.
 *
 * On failure, report the condition and where it is. The failure path is a
 * function so that a local named exit cannot hide it.
 *
 * In C++ (the gtest files in agx_tests) the check throws. gtest catches the
 * exception, prints its message, marks the running test as failed by name and
 * goes on with the next test. Exiting would end the whole binary: the
 * remaining tests would not run, and gtest would not name the failed one.
 * The checks sit in helpers that return values, where gtest's ASSERT_*()
 * cannot be used. In C the check prints and exits nonzero.
 */
#if defined(__cplusplus) && (defined(__cpp_exceptions) || defined(_CPPUNWIND))

extern "C++" {
#include <stdexcept>
#include <string>

[[noreturn]] static inline void
agx_test_check_failed(const char *file, int line, const char *func,
                      const char *condition)
{
   throw std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                            ": " + func + ": check failed: " + condition);
}
}

#else

#include <stdio.h>
#include <stdlib.h>

#ifdef __GNUC__
__attribute__((noreturn))
#endif
static inline void
agx_test_check_failed(const char *file, int line, const char *func,
                      const char *condition)
{
   fprintf(stderr, "%s:%d: %s: check failed: %s\n", file, line, func,
           condition);
   exit(1);
}

#endif

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x))                                                                \
         agx_test_check_failed(__FILE__, __LINE__, __func__, #x);              \
   } while (0)
