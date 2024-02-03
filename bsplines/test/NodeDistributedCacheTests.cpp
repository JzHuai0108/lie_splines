/*
 * NodeDistributedCacheTests.cpp
 *
 *  Created on: Oct 4, 2012
 *      Author: hannes
 */
#include "bsplines/NodeDistributedCache.hpp"
#include "gtest/gtest.h"
#include <sm/assert_macros.hpp>

using namespace nodecache;

struct TestNode {
  NodeDistributedCache<TestNode>::PerNodeCache cache;

public:
  NodeDistributedCache<TestNode>::PerNodeCache &accessCache() { return cache; }
};

struct TestValue {
  int i;

  TestValue(int i = 0) : i(i) {}

  TestValue(const TestValue &v) : i(v.i) {}

  // to silence the warning: implicitly-declared ‘TestValue& TestValue::operator=(const TestValue&)’ is deprecated.
  // per https://github.com/tsduck/tsduck/issues/205
  TestValue& operator=(const TestValue& other) = default;

  ~TestValue() {}
};

typedef NodeDistributedCache<TestNode> TestCache;

TEST(NodeDistributedCacheTestSuite, testInitialization) {
  TestCache cache;

  {
    auto testSlot = cache.registerCacheableValue<TestValue>();

    TestNode testNode;

    int val = 3238;
    testSlot->accessValue(testNode) = TestValue(val);

    SM_ASSERT_EQ(std::runtime_error, testSlot->accessValue(testNode).i, val,
                 "");
  }
}
