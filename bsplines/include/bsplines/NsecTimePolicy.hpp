/*
 * NsecTimePolicy.hpp
 *
 *  Created on: Sep 16, 2013
 *      Author: hannes
 */

#ifndef NSECTIMEPOLICY_HPP_
#define NSECTIMEPOLICY_HPP_

#include "SimpleTypeTimePolicy.hpp"
#include <sm/timing/NsecTimeUtilities.hpp>

namespace bsplines {

struct NsecTimePolicy : public SimpleTypeTimePolicy<sm::timing::NsecTime> {
  constexpr inline static sm::timing::NsecTime getOne() {
    return sm::timing::NsecTime(1E9);
  }

  inline static double getTimeAsDouble(time_t t) {
    time_t m = t / getOne();
    double n = (double)(t - m * getOne()) / getOne();
    return (double)m + n;
  }
};

} // namespace bsplines

#endif /* NSECTIMEPOLICY_HPP_ */
