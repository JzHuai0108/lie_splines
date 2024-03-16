/*
 * BSplineKnotArithmetics.hpp
 *
 *  Created on: May 10, 2012
 *      Author: hannes
 */

#ifndef BSPLINEKNOTARITHMETICS_HPP_
#define BSPLINEKNOTARITHMETICS_HPP_

#include <sm/assert_macros.hpp>

#include <deque>
#include <iostream>
#include <random>
#include <vector>

namespace bsplines {

template <typename Time_> class KnotIndexResolver {
public:
  virtual int getKnotIndexAtTime(Time_ t) const = 0;
  virtual ~KnotIndexResolver() {}
};

template <typename Time_> class KnotGenerator {
public:
  virtual bool hasNextKnot() const = 0;
  virtual Time_ getNextKnot() = 0;
  virtual void jumpOverNextKnots(int amount) {
    for (int i = 0; i < amount; i++)
      getNextKnot();
  };
  virtual bool hasKnotIndexResolver() { return false; }
  virtual const KnotIndexResolver<Time_> &getKnotIndexResolver() const {
    throw std::runtime_error("unsupported operation");
  };
  virtual bool supportsAppending() const { return false; }
  virtual void extendBeyondTime(const Time_ /* beyondThisTime */) {
    throw std::runtime_error("unsupported operation");
  }
  virtual ~KnotGenerator() {}
};

namespace knot_arithmetics {
// For instance, for a 4th order bspline of one valid time segment, the number of required
// control vertices is 4, and the number of required knots is 8. This can be easily visualized
// on a graph, noting that one b spline function is nonzero over 4 time segments.
inline int getNumControlVerticesRequired(int numTimeSegments, int splineOrder) {
  return numTimeSegments + splineOrder - 1;
}

inline int getNumKnotsRequired(int numTimeSegments, int splineOrder) {
  return getNumControlVerticesRequired(numTimeSegments, splineOrder) +
         splineOrder;
}

inline int getNumValidTimeSegments(int numKnots, int splineOrder) {
  int nv = numKnots - 2 * splineOrder + 1;
  return std::max(nv, 0);
}

inline int getNumRequiredPreambleKnots(int splineOrder) {
  return splineOrder - 1;
}

template <typename TTimePolicy>
class UniformTimeCalculator
    : public KnotIndexResolver<typename TTimePolicy::time_t> {
public:
  typedef typename TTimePolicy::time_t time_t;

private:
  const time_t _minValidTime, _maxValidTime;
  const int _numSegments;
  const int _splineOrder;

public:
  inline UniformTimeCalculator(int splineOrder, const time_t minValidTime,
                               const time_t maxValidTime, int numSegments)
      : _minValidTime(minValidTime), _maxValidTime(maxValidTime),
        _numSegments(numSegments), _splineOrder(splineOrder) {}

  time_t getTimeByKnotIndex(int knotIndex) const {
    SM_ASSERT_GE_LT_DBG(std::runtime_error, knotIndex, 0,
                        getNumKnotsRequired(_numSegments, _splineOrder),
                        " knot indices are only valid in the given range");
    return TTimePolicy::linearlyInterpolate(
        _minValidTime, _maxValidTime, _numSegments,
        knotIndex - getNumRequiredPreambleKnots(_splineOrder));
  }

  virtual int getKnotIndexAtTime(time_t t) const {
    return TTimePolicy::getSegmentNumber(_minValidTime, _maxValidTime,
                                         _numSegments, t) +
           getNumRequiredPreambleKnots(_splineOrder);
  }

  virtual ~UniformTimeCalculator() {}
};

} // namespace knot_arithmetics

template <typename TimePolicy_>
class IntervalUniformKnotGenerator
    : public KnotGenerator<typename TimePolicy_::time_t> {
public:
  typedef typename TimePolicy_::time_t time_t;
  inline IntervalUniformKnotGenerator(int splineOrder, time_t tMin, time_t tMax,
                                      int numSegments)
      : _timeCalculator(splineOrder, tMin, tMax, numSegments), _nextIndex(0),
        _numKnots(
            knot_arithmetics::getNumKnotsRequired(numSegments, splineOrder)) {
    SM_ASSERT_GT(std::runtime_error, numSegments, 0,
                 "Number of segments must not be zero.");
    SM_ASSERT_GT(std::runtime_error, tMax, tMin,
                 "The max time is less than the min time");
  }
  virtual bool hasNextKnot() const { return _nextIndex < _numKnots; };
  virtual time_t getNextKnot() {
    return _timeCalculator.getTimeByKnotIndex(_nextIndex++);
  };
  virtual bool hasKnotIndexResolver() { return true; }
  virtual const KnotIndexResolver<time_t> &getKnotIndexResolver() const {
    return _timeCalculator;
  };
  virtual ~IntervalUniformKnotGenerator() {}

private:
  const knot_arithmetics::UniformTimeCalculator<TimePolicy_> _timeCalculator;
  int _nextIndex;
  const int _numKnots;
};

template <typename TimePolicy_>
class DeltaUniformKnotGenerator
    : public KnotGenerator<typename TimePolicy_::time_t> {
public:
  typedef typename TimePolicy_::time_t time_t;
  typedef typename TimePolicy_::duration_t duration_t;
  inline DeltaUniformKnotGenerator(int splineOrder, time_t start,
                                   time_t beyondThisTime, duration_t delta,
                                   bool splineIsAlreadyInitialized = false)
      : _splineOrder(splineOrder), _delta(delta),
        _lastKnot(TimePolicy_::addScaledDuration(
            start, delta,
            splineIsAlreadyInitialized
                ? -1
                : -(knot_arithmetics::getNumRequiredPreambleKnots(splineOrder) +
                    1))),
        _beyondThisTime(getExtendedEndTime(beyondThisTime)) {}

  virtual bool hasNextKnot() const { return _lastKnot < _beyondThisTime; };
  virtual time_t getNextKnot() {
    return (_lastKnot = TimePolicy_::addScaledDuration(_lastKnot, _delta, 1));
  };
  virtual void extendBeyondTime(const time_t beyondThisTime) {
    _beyondThisTime = getExtendedEndTime(beyondThisTime);
  }
  virtual bool supportsAppending() const { return true; }
  virtual ~DeltaUniformKnotGenerator() {}

private:
  inline time_t getExtendedEndTime(time_t time) {
    return TimePolicy_::addScaledDuration(time, _delta, _splineOrder - 1);
  }
  int _splineOrder;
  duration_t _delta;
  time_t _lastKnot, _beyondThisTime;
};

template <typename TimePolicy_>
class DeltaFreeKnotGenerator
    : public KnotGenerator<typename TimePolicy_::time_t> {
public:
  typedef typename TimePolicy_::time_t time_t;
  typedef typename TimePolicy_::duration_t duration_t;

  inline DeltaFreeKnotGenerator() {}

  inline DeltaFreeKnotGenerator(int splineOrder, time_t start,
                                time_t beyondThisTime, duration_t delta,
                                bool splineIsAlreadyInitialized = false)
      : _splineOrder(splineOrder), _delta(delta),
        _lastKnot(TimePolicy_::addScaledDuration(
            start, delta,
            splineIsAlreadyInitialized
                ? -1
                : -(knot_arithmetics::getNumRequiredPreambleKnots(splineOrder) +
                    1))) {
    _beyondThisTime = getExtendedEndTime(beyondThisTime);
  }

  /**
   * @brief DeltaFreeKnotGenerator
   * @param splineOrder
   * @param startToEndValidKnots \f$ [t_0, t_1, \cdots, t_n] \f$ where
   * $[t_0, t_1), \cdots, [t_{n-1}, t_n)$ are n valid time segments.
   */
  inline DeltaFreeKnotGenerator(
      int splineOrder, const typename std::vector<time_t> &startToEndValidKnots) {
    duration_t validTimeInterval = startToEndValidKnots.back() - startToEndValidKnots.front();
    duration_t delta = validTimeInterval / (startToEndValidKnots.size() - 1u);
    init(splineOrder, startToEndValidKnots, delta);
  }

  inline DeltaFreeKnotGenerator(
      int splineOrder, const typename std::vector<time_t> &startToEndValidKnots, duration_t delta) {
    init(splineOrder, startToEndValidKnots, delta);
  }

  inline void init(int splineOrder, const typename std::vector<time_t> &startToEndValidKnots, duration_t delta) {
    _splineOrder = splineOrder;
    _delta = delta;
    _lastKnot = TimePolicy_::addScaledDuration(
        startToEndValidKnots.front(), _delta,
        -(knot_arithmetics::getNumRequiredPreambleKnots(splineOrder) + 1));

    for (int i = 1; i < splineOrder; ++i) {
      time_t t = _lastKnot + _delta * i;
      _predefinedKnots.push_back(t);
    }
    _predefinedKnots.insert(_predefinedKnots.end(),
                            startToEndValidKnots.begin(),
                            startToEndValidKnots.end());
    for (int i = 1; i < splineOrder; ++i) {
      _predefinedKnots.push_back(startToEndValidKnots.back() + i * _delta);
    }
    _beyondThisTime = _predefinedKnots.back();
  }

  /**
   * @brief init
   * @param splineOrder
   * @param startToEndKnots all knots including padding knots
   */
  inline void initWithAllKnots(int splineOrder, const typename std::vector<time_t> &startToEndKnots) {
    _splineOrder = splineOrder;
    time_t start = startToEndKnots.at(knot_arithmetics::getNumRequiredPreambleKnots(splineOrder));
    time_t beyondThisTime = *(startToEndKnots.end() - splineOrder);
    int numValidSegments = knot_arithmetics::getNumValidTimeSegments(startToEndKnots.size(), splineOrder);
    _delta = (beyondThisTime - start) / numValidSegments;
    _lastKnot = TimePolicy_::addScaledDuration(startToEndKnots.front(), _delta, -1);
    _predefinedKnots.insert(_predefinedKnots.end(),
                            startToEndKnots.begin(),
                            startToEndKnots.end());
    _beyondThisTime = _predefinedKnots.back();
  }

  /**
   * @brief DeltaFreeKnotGenerator
   * @param splineOrder
   * @param start the start of the valid time segments
   * @param beyondThisTime the end of the valid time segments.
   * @param numValidSegments
   * @param knotstddev: disturb internal knots of valid time segments with a Gaussian noise of std dev.
   */
  inline DeltaFreeKnotGenerator(int splineOrder, time_t start,
                                time_t beyondThisTime, int numValidSegments,
                                duration_t knotstddev)
      : _splineOrder(splineOrder), _delta((beyondThisTime - start) / numValidSegments) {
    _lastKnot = TimePolicy_::addScaledDuration(
        start, _delta,
        -(knot_arithmetics::getNumRequiredPreambleKnots(splineOrder) + 1));

    for (int i = 1; i < splineOrder; ++i) {
      time_t t = _lastKnot + _delta * i;
      _predefinedKnots.push_back(t);
    }
    std::default_random_engine generator;
    std::normal_distribution<double> dist(0.0, knotstddev);
    for (int i = 0; i < numValidSegments; ++i) {
      _predefinedKnots.push_back(start + i * _delta + dist(generator));
    }
    for (int i = 0; i < splineOrder; ++i) {
      _predefinedKnots.push_back(beyondThisTime + i * _delta);
    }
    _beyondThisTime = _predefinedKnots.back();
  }

  virtual bool hasNextKnot() const { return _lastKnot < _beyondThisTime; };
  virtual time_t getNextKnot() {
    time_t nextKnot = TimePolicy_::addScaledDuration(_lastKnot, _delta, 1);
    for (auto it = _predefinedKnots.begin(); it != _predefinedKnots.end();
         ++it) {
      time_t nextPredefinedKnot = *it;
      if (nextPredefinedKnot > _lastKnot) {
        nextKnot = nextPredefinedKnot;
        break;
      }
    }
    _lastKnot = nextKnot;
    return nextKnot;
  };
  virtual void extendBeyondTime(const time_t beyondThisTime) {
    _beyondThisTime = getExtendedEndTime(beyondThisTime);
  }
  virtual bool supportsAppending() const { return true; }
  virtual ~DeltaFreeKnotGenerator() {}
  bool addPredefinedKnot(const time_t &t) {
    if (_predefinedKnots.size() < 1) {
      _predefinedKnots.push_back(t);
      return true;
    }
    time_t lastPredefinedKnot = _predefinedKnots.back();
    if (t > lastPredefinedKnot) {
      _predefinedKnots.push_back(t);
      return true;
    }
    return false;
  }

private:
  inline time_t getExtendedEndTime(time_t time) {
    if (_predefinedKnots.size() < 1) {
      return TimePolicy_::addScaledDuration(time, _delta, _splineOrder - 1);
    }
    while (_predefinedKnots.front() < time) {
      _predefinedKnots.pop_front();
    }
    auto it = _predefinedKnots.begin();
    // increment now by splineorder -1
    for (int i = 0; i < _splineOrder - 1; i++) {
      ++it;
      SM_ASSERT_TRUE(std::runtime_error, it != _predefinedKnots.end(),
                     "Not enough predefined knots!");
    }
    return *it;
  }
  int _splineOrder;
  duration_t _delta;
  time_t _lastKnot, _beyondThisTime;
  typename std::deque<time_t> _predefinedKnots;
};

} // namespace bsplines

#endif /* BSPLINEKNOTARITHMETICS_HPP_ */
