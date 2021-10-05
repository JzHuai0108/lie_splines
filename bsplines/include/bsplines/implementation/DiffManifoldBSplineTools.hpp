/*
 * DiffManifoldBSplineTools.hpp
 *
 *  Created on: Aug 27, 2013
 *      Author: hannes
 */

#ifndef DIFFMANIFOLDBSPLINETOOLS_HPP_
#define DIFFMANIFOLDBSPLINETOOLS_HPP_

namespace bsplines {
namespace internal {

template <typename Iterator>
inline int moveIterator(Iterator &it, const Iterator &limit, int steps) {
  if (steps == 0)
    return 0;
  int count = 0;
  if (steps > 0) {
    for (int c = steps; c > 0; c--) {
      if (it == limit)
        break;
      it++;
      count++;
    }
  } else {
    for (int c = -steps; c > 0; c--) {
      if (it == limit)
        break;
      it--;
      count--;
    }
  }

  return count;
}

template <typename Iterator>
inline Iterator getMovedIterator(const Iterator &it, const Iterator &limit,
                                 int steps) {
  Iterator nIt(it);
  moveIterator(nIt, limit, steps);
  return nIt;
}

} // namespace internal

inline int factorial(int i) {
  SM_ASSERT_LT_DBG(std::runtime_error, i, 13,
                   "factorial is only supported up to 12");
  if (i == 0)
    return 1;
  long ret = 1;
  for (; i > 0; i--)
    ret *= i;
  return ret;
}

} // namespace bsplines

#endif /* DIFFMANIFOLDBSPLINETOOLS_HPP_ */
