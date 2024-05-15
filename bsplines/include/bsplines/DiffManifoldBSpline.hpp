/*
 * DiffManifoldBSpline.hpp
 *
 *  Created on: Apr 23, 2012
 *      Author: Hannes Sommer
 */

#ifndef RIEMANNIANBSPLINE_HPP_
#define RIEMANNIANBSPLINE_HPP_

#include "DynamicOrTemplateInt.hpp"
#include "ExternalIncludes.hpp"
#include "KnotArithmetics.hpp"
#include "SimpleTypeTimePolicy.hpp"
#include "manifolds/DiffManifold.hpp"
#include <gtest/gtest_prod.h>

namespace bsplines {
typedef SimpleTypeTimePolicy<double> DefaultTimePolicy;

template <typename TDiffManifoldBSplineConfiguration,
          typename TConfigurationDerived = TDiffManifoldBSplineConfiguration>
class DiffManifoldBSpline {};

template <typename TDiffManifoldConfiguration,
          int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = DefaultTimePolicy>
struct DiffManifoldBSplineConfiguration : public TDiffManifoldConfiguration {
public:
  typedef DiffManifoldBSplineConfiguration<TDiffManifoldConfiguration,
                                           ISplineOrder, TTimePolicy>
      Conf;

  typedef eigenTools::DynamicOrTemplateInt<ISplineOrder> SplineOrder;

  typedef DiffManifoldBSpline<Conf> BSpline;
  typedef TDiffManifoldConfiguration ManifoldConf;
  typedef TTimePolicy TimePolicy;

  DiffManifoldBSplineConfiguration(
      TDiffManifoldConfiguration manifoldConfiguration,
      int splineOrder = ISplineOrder)
      : TDiffManifoldConfiguration(manifoldConfiguration),
        _splineOrder(splineOrder) {}
#if __cplusplus >= 201103L
  DiffManifoldBSplineConfiguration(const DiffManifoldBSplineConfiguration &) =
      default;
  DiffManifoldBSplineConfiguration() = default;
#endif

  const SplineOrder getSplineOrder() const { return _splineOrder; }

private:
  SplineOrder _splineOrder;
};

template <typename scalar_t> class VertexRange {
public:
  virtual ~VertexRange() {}
  virtual const scalar_t *front() const = 0;
  virtual const scalar_t *back() const = 0;
  virtual const scalar_t *next() = 0;
  virtual const scalar_t *previous() = 0;
  virtual void incrementFront() = 0;
  virtual void decrementBack() = 0;

  virtual bool hasNext() { return false; };
  virtual bool hasPrevious() { return false; };
  int kPointSize;
};

template <typename scalar_t> class ParameterRange : public VertexRange<scalar_t> {
public:
  /**
   * @brief ParameterRange
   * @param parameters pointers of control vertices and other variables
   * @param firstUsedIndex index of the first control vertex of use in parameters.
   * @param lastUsedIndex index of the last control vertex of use in parameters.
   */
  ParameterRange(
      scalar_t const *const *parameters,
      int firstUsedIndex, int lastUsedIndex, int pointsize)
      : parameters_(parameters), firstUsedIndex_(firstUsedIndex),
        lastUsedIndex_(lastUsedIndex) {
    this->kPointSize = pointsize;
  }

  const scalar_t *front() const final {
    return reinterpret_cast<const scalar_t *>(parameters_[firstUsedIndex_]);
  }
  const scalar_t *back() const final {
    return reinterpret_cast<const scalar_t *>(parameters_[lastUsedIndex_]);
  }
  const scalar_t *next() final {
    ++firstUsedIndex_;
    return reinterpret_cast<const scalar_t *>(parameters_[firstUsedIndex_]);
  }
  const scalar_t *previous() final {
    --lastUsedIndex_;
    return reinterpret_cast<const scalar_t *>(parameters_[lastUsedIndex_]);
  }

  void incrementFront() final {
    ++firstUsedIndex_;
  }

  void decrementBack() final {
    --lastUsedIndex_;
  }

  bool hasNext() final { return lastUsedIndex_ - firstUsedIndex_ >= 0; };
  bool hasPrevious() final { return lastUsedIndex_ - firstUsedIndex_ >= 0; };

private:
  scalar_t const *const *parameters_;
  int firstUsedIndex_;
  int lastUsedIndex_;
};

template <typename SEGCONSTITER, typename scalar_t>
class SegmentConstRange : public VertexRange<scalar_t> {
public:
  SegmentConstRange(SEGCONSTITER firstRelevantSegmentIt,
                    SEGCONSTITER lastRelevantSegmentIt)
      : firstRelevantSegmentIt_(firstRelevantSegmentIt),
        lastRelevantSegmentIt_(lastRelevantSegmentIt) {
    VertexRange<scalar_t>::kPointSize = firstRelevantSegmentIt_->getControlVertex().size();
  }

  const scalar_t *front() const final {
    return firstRelevantSegmentIt_->getControlVertex().data();
  }

  const scalar_t *back() const final {
    return lastRelevantSegmentIt_->getControlVertex().data();
  }

  const scalar_t *next() final {
    firstRelevantSegmentIt_++;
    return firstRelevantSegmentIt_->getControlVertex().data();
  }

  const scalar_t *previous() final {
    lastRelevantSegmentIt_--;
    return lastRelevantSegmentIt_->getControlVertex().data();
  }

  void incrementFront() final {
    firstRelevantSegmentIt_++;
  }

  void decrementBack() final {
    lastRelevantSegmentIt_--;
  }

  bool hasNext() final {
    return std::distance(firstRelevantSegmentIt_, lastRelevantSegmentIt_) >=
           0;
  };
  bool hasPrevious() final {
    return std::distance(firstRelevantSegmentIt_, lastRelevantSegmentIt_) >=
           0;
  };

private:
  SEGCONSTITER firstRelevantSegmentIt_;
  SEGCONSTITER lastRelevantSegmentIt_;
};

namespace internal {
namespace state {
enum SplineState { CONSTRUCTING, EVALUABLE };
}

template <typename TDiffManifoldBSplineConfiguration>
struct DiffManifoldBSplineTraits {
  enum { NeedsCumulativeBasisMatrices = false };
};

template <typename TDiffManifoldBSplineConfiguration> struct SegmentData {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  typedef typename TDiffManifoldBSplineConfiguration::Manifold Manifold;
  typedef typename Manifold::point_t point_t;
  typedef typename TDiffManifoldBSplineConfiguration::TimePolicy::time_t time_t;
  typedef Eigen::Matrix<typename Manifold::scalar_t,
                        TDiffManifoldBSplineConfiguration::SplineOrder::VALUE,
                        TDiffManifoldBSplineConfiguration::SplineOrder::VALUE>
      basis_matrix_t;

public:
  inline point_t &getControlVertex() { return _point; }
  inline basis_matrix_t &getBasisMatrix() { return _basisMatrix; }

  inline void setControlVertex(const point_t &point) { _point = point; }

  inline const point_t &getControlVertex() const { return _point; }
  inline typename Manifold::scalar_t *getControlData() { return _point.data(); }
  inline const basis_matrix_t &getBasisMatrix() const { return _basisMatrix; }
  inline time_t getKnot() const { return _t; }
  inline time_t getTime() const { return getKnot(); }
  inline uint64_t getId() const { return _id; }
  inline void setId(uint64_t id) { _id = id; }

  inline SegmentData(const TDiffManifoldBSplineConfiguration &conf,
                     const typename TDiffManifoldBSplineConfiguration::Manifold
                         & /* manifold */,
                     const time_t &t, const point_t &point)
      : _point(point),
        _basisMatrix((int)conf.getSplineOrder(), (int)conf.getSplineOrder()),
        _t(t), _id(0u) {}

protected:
  point_t _point;
  basis_matrix_t _basisMatrix;
  time_t _t;
  uint64_t _id;
};

template <typename TDiffManifoldBSplineConfiguration>
struct SegmentMap
    : public std::map<
          typename TDiffManifoldBSplineConfiguration::TimePolicy::time_t,
          SegmentData<TDiffManifoldBSplineConfiguration>,
          std::less<
              typename TDiffManifoldBSplineConfiguration::TimePolicy::time_t>,
          Eigen::aligned_allocator<
              std::pair<const typename TDiffManifoldBSplineConfiguration::
                            TimePolicy::time_t,
                        SegmentData<TDiffManifoldBSplineConfiguration>>>> {
  typedef SegmentData<TDiffManifoldBSplineConfiguration> segment_data_t;
  typedef typename segment_data_t::point_t point_t;
  typedef typename segment_data_t::basis_matrix_t basis_matrix_t;
  typedef typename TDiffManifoldBSplineConfiguration::TimePolicy::time_t time_t;
  typedef typename std::map<
      time_t, segment_data_t, std::less<time_t>,
      Eigen::aligned_allocator<std::pair<const time_t, segment_data_t>>>
      parent_t;
  typedef typename parent_t::iterator SegmentMapIterator;
  typedef typename parent_t::const_iterator SegmentMapConstIterator;

  template <class ForwardIterator, typename time_t_jet>
    ForwardIterator upper_bound_jet(const time_t_jet& val)
  {
    // adapted from template code at https://cplusplus.com/reference/algorithm/upper_bound/
    ForwardIterator first = this->begin();
    ForwardIterator it;
    typename std::iterator_traits<ForwardIterator>::difference_type count, step;
    count = this->size();
    while (count>0)
    {
      it = first; step=count/2; std::advance (it,step);
      time_t_jet tj(TDiffManifoldBSplineConfiguration::TimePolicy::getTimeAsDouble(it->first));
      if (!(val<tj))                 // or: if (!comp(val,*it)), for version (2)
        { first=++it; count-=step+1;  }
      else count=step;
    }
    return first;
  }

  template <typename SEGMENTDATA, typename BASE>
  struct SegmentIteratorT : public BASE {
    SegmentIteratorT() {}
    SegmentIteratorT(const BASE &it) : BASE(it) {}
    inline const time_t &getKnot() const {
      return (*static_cast<const BASE *>(this))->first;
    }
    inline const time_t &getTime() const { return getKnot(); }
    inline SEGMENTDATA &operator*() const {
      return (*static_cast<const BASE *>(this))->second;
    }
    inline SEGMENTDATA *operator->() const {
      return &(*static_cast<const BASE *>(this))->second;
    }
  };

  struct SegmentConstIterator
      : public SegmentIteratorT<const segment_data_t, SegmentMapConstIterator> {
    SegmentConstIterator() {}
    SegmentConstIterator(const SegmentMapIterator &it)
        : SegmentIteratorT<const segment_data_t, SegmentMapConstIterator>(it) {}
    SegmentConstIterator(const SegmentMapConstIterator &it)
        : SegmentIteratorT<const segment_data_t, SegmentMapConstIterator>(it) {}
  };

  struct SegmentIterator
      : public SegmentIteratorT<segment_data_t, SegmentMapIterator> {
    SegmentIterator() {}
    SegmentIterator(const SegmentMapIterator &it)
        : SegmentIteratorT<segment_data_t, SegmentMapIterator>(it) {}
  };
};

template <typename Spline, int IMaximalDerivativeOrder> struct get_evaluator {
  typedef typename Spline::template Evaluator<IMaximalDerivativeOrder> type;
};

template <typename Spline, typename ScalarJet, int IMaximalDerivativeOrder> struct get_evaluator_jet {
  typedef typename Spline::template EvaluatorJet<ScalarJet, IMaximalDerivativeOrder> type;
};


template <typename Spline> class AssertInitializedSpline {
public:
  AssertInitializedSpline(const Spline &s) { s.assertEvaluable(); }
};
} // namespace internal

template <typename TSpline> class BSplineFitter;

template <typename TDiffManifoldConfiguration, int ISplineOrder,
          typename TTimePolicy, typename TConfigurationDerived>
class DiffManifoldBSpline<
    DiffManifoldBSplineConfiguration<TDiffManifoldConfiguration, ISplineOrder,
                                     TTimePolicy>,
    TConfigurationDerived> {
public:
  SM_DEFINE_EXCEPTION(Exception, std::runtime_error);

  typedef TConfigurationDerived configuration_t;
  typedef typename configuration_t::BSpline spline_t;
  typedef typename configuration_t::Manifold manifold_t;
  typedef typename manifold_t::scalar_t scalar_t;
  typedef typename manifold_t::point_t point_t;
  typedef typename manifold_t::tangent_vector_t tangent_vector_t;
  typedef typename manifold_t::dmatrix_t dmatrix_t;

  typedef typename configuration_t::TimePolicy TimePolicy;
  typedef typename TimePolicy::time_t time_t;
  typedef typename TimePolicy::duration_t duration_t;

  enum {
    SplineOrder = configuration_t::SplineOrder::VALUE,
    Dimension = manifold_t::Dimension,
    PointSize = manifold_t::PointSize,
    NeedsCumulativeBasisMatrices = internal::DiffManifoldBSplineTraits<
        TConfigurationDerived>::NeedsCumulativeBasisMatrices
  };

  typedef Eigen::Matrix<scalar_t, manifold_t::PointSize,
                        multiplyEigenSize(Dimension, SplineOrder)>
      full_jacobian_t;
  typedef Eigen::Matrix<scalar_t, SplineOrder, 1> SplineOrderVector;
  typedef Eigen::Matrix<scalar_t, SplineOrder, SplineOrder>
      SplineOrderSquareMatrix;

#if __cplusplus >= 201103L
public:
  // Deprecated: Only for compatibility with the pre C++11 type maps, which are
  // template aliases when c++11 is available.
  typedef TConfigurationDerived CONF;
  typedef typename CONF::BSpline TYPE;
  typedef typename CONF::BSpline BSpline;
#endif

public:
  typedef internal::SegmentMap<configuration_t> segment_map_t;
  typedef typename segment_map_t::segment_data_t segment_data_t;

protected:
  typedef typename segment_map_t::SegmentMapIterator SegmentMapIterator;
  typedef
      typename segment_map_t::SegmentMapConstIterator SegmentMapConstIterator;

public:
  typedef typename segment_map_t::SegmentIterator SegmentIterator;
  typedef typename segment_map_t::SegmentConstIterator SegmentConstIterator;

  DiffManifoldBSpline(const configuration_t &configuration)
      : _configuration(configuration), _state(internal::state::CONSTRUCTING),
        _manifold(configuration), _segments(new segment_map_t()) {}

  DiffManifoldBSpline(const DiffManifoldBSpline &other)
      : _configuration(other._configuration), _state(other._state),
        _manifold(other._manifold),
        _segments(new segment_map_t(*other._segments)) {
    if (isInitialized())
      initIterators();
  }
  DiffManifoldBSpline(DiffManifoldBSpline && /* other */) = default;

  DiffManifoldBSpline &operator=(const DiffManifoldBSpline &other);
  DiffManifoldBSpline &operator=(DiffManifoldBSpline &&other) = default;

  inline typename configuration_t::SplineOrder getSplineOrder() const {
    return _configuration.getSplineOrder();
  }
  inline typename configuration_t::Dimension getDimension() const {
    return _configuration.getDimension();
  }
  inline typename configuration_t::PointSize getPointSize() const {
    return _configuration.getPointSize();
  }

  inline const manifold_t &getManifold() const;

  inline SegmentConstIterator getAbsoluteBegin() const;

  inline SegmentIterator getAbsoluteBegin();

  inline SegmentConstIterator getAbsoluteEnd() const;

  inline SegmentIterator getAbsoluteEnd();
  /**
   * @brief get the first knot / control vertex contributing to the first valid time segment.
   */
  inline SegmentIterator getControlVertexBegin();

  inline SegmentConstIterator getControlVertexBegin() const;

  /**
   * @brief get the knot / control vertex beyond the last one contributing to the last valid time segment.
   */
  inline SegmentIterator getControlVertexEnd();

  inline SegmentConstIterator getControlVertexEnd() const;

  int getNumKnotsRequired(int validSegments) const;
  int getMinimumKnotsRequired() const { return getNumKnotsRequired(1); };
  int getNumControlVerticesRequired(int validSegments) const;

  inline size_t getAbsoluteNumberOfSegments() const;

  inline void addKnot(const time_t &time);

  /**
   * @brief addControlVertex
   * @param time
   * @param point
   * @param reset if true, reset the control vertex corresponding to knot at
   * time if it exists.
   */
  void addControlVertex(const time_t &time, const point_t &point,
                        bool reset = true);

  void init();

  void addKnots(const Eigen::VectorXd &knotTimes);
  void addKnotsAndControlVertices(const Eigen::VectorXd &knotTimes,
                                  const Eigen::MatrixXd &controlVertices);

  void initWithKnots(const Eigen::VectorXd &knotTimes);
  void initWithKnotsAndControlVertices(const Eigen::VectorXd &knotTimes,
                                       const Eigen::MatrixXd &controlVertices);

  /**
   * Iterates a callback function over the first
   * manipulateTheFirstNControlVertices control vertices relevant for this slice
   * (after moving from begin() by offset).
   * @param controlVertexManipulator This callback function manipulates the
   * control vertex having the index given by the first argument.
   * @param manipulateTheFirstNControlVertices That much control vertices will
   * be given to the manipulator starting from the first relevant control
   * vertex.
   * @param offset
   */
  void manipulateControlVertices(
      std::function<void(int index, point_t &controlVertex)>
          controlVertexManipulator,
      int manipulateTheFirstNControlVertices, int offset = 0);
  /**
   * Same as above but with an additional starting time. The control vertices
   * are changed starting at the one reached after moving offset from the first
   * relevant for startingAtFirstRelevantControlVertexForThisTime time.
   * @param controlVertexManipulator
   * @param manipulateTheFirstNControlVertices
   * @param startingAtFirstRelevantControlVertexForThisTime
   * @param offset
   */
  void manipulateControlVertices(
      std::function<void(int index, point_t &controlVertex)>
          controlVertexManipulator,
      int manipulateTheFirstNControlVertices,
      const time_t startingAtFirstRelevantControlVertexForThisTime,
      int offset = 0);

  void print();

  std::vector<scalar_t *> getControlVertexPointers();

  /**
   * Sets as much control vertices of the spline as contained in the
   * controlVertices matrix. Starting at the first relevant control vertex. It
   * it or its transposed must be (dim * n) x 1 or dim x n, where n is the
   * number of contained control vertices.
   * @param controlVertices
   */
  void setControlVertices(const Eigen::MatrixXd &controlVertices);

  /**
   * Same as above but with an additional starting time. The control vertices
   * are changed starting at the the one reached after moving offset from the
   * first relevant for startingAtFirstRelevantControlVertexForThisTime time.
   * @param controlVertices
   * @param startingAtFirstRelevantControlVertexForThisTime
   * @param offset
   */
  void setControlVertices(
      const Eigen::MatrixXd &controlVertices,
      const time_t startingAtFirstRelevantControlVertexForThisTime,
      int offset = 0);

  void initConstantSpline(KnotGenerator<time_t> &knotGenerator,
                          const point_t &constant);
  void initConstantUniformSpline(const time_t &tMin, const time_t &tMax,
                                 int numSegments, const point_t &constant);

  /**
   * @brief initRandomUniformSpline
   * @param tMin
   * @param tMax
   * @param numSegments number of valid time segments.
   * @param staticInit start from stationary mode?
   */
  void initRandomUniformSpline(const time_t &tMin, const time_t &tMax,
                               int numSegments, bool staticInit = false);

  /**
   * @brief initRandomSpline
   * @param tMin the min time at the left end of the spline's valid time zone.
   * @param tMax the max time at the right end of the spline's valid time zone.
   * @param numSegments number of valid time segments.
   * @param staticInit start from stationary mode?
   * @param uniform initialize a uniform spline?
   */
  void initRandomSpline(const time_t &tMin, const time_t &tMax, int numSegments,
                        bool staticInit = false, bool uniform = true);

  inline DeltaUniformKnotGenerator<TimePolicy>
  initConstantUniformSplineWithKnotDelta(const time_t &tMin,
                                         const time_t &beyondThisTime,
                                         const duration_t knotDelta,
                                         const point_t &constant);
  /**
   * @brief Append a segment at ordered valid knots to the spline. Works for both nonuniform and uniform splines.
   * @param the start of orderedValidKnots is supposed to be greater than the right knot of the last valid time segment.
   * @param paddingDelta is the interval for the uniform tail
   * @param value will be assigned to control vertices since (including) the right knot of the previous last valid segment.
   * @return SegmentIterator pointing to the first newly added knot.
   * int for the number of newly added knots.
   */
  std::pair<SegmentIterator, int>
  appendSegments(const std::vector<time_t> &orderedValidKnots,
                 const duration_t paddingDelta, const point_t *value);

  /**
   * Appends numSegments knots to the spline, such that after that the last 2 +
   * numSegments knots in the spline are uniformly spaced. These knots are all
   * in the future (i.e. greater or equal to getMaxTime() result before the knot
   * was appended. The new value of getMaxTime() will be the knot position
   * numSegmetns after the one with the former getMaxTime value.
   *
   * This is only allowed on slices up to the splines end. Then it extends the
   * slice as well.
   *
   * @param numSegments the number of segments to be added or negative to
   * activate beyondThisTime as end condition.
   * @param value the value for the newly relevant control vertices may be
   * nullptr. Then the manifold's default point is used.
   * @param beyondThisTime If numSegments < 0 then segments are added until
   * getMaxTime is greater then beyondThisTime.
   * @return returns the new maximal time.
   */
  time_t appendSegmentsUniformly(unsigned int numSegments = 1,
                                 const point_t *value = nullptr,
                                 const time_t beyondThisTime = time_t());

  /**
   * @deprecated This function does not work with nonuniform knots. Use @appendSegments with ordered knots instead.
   * @brief Appends numSegments knots to the spline, according to given KnotGenerator.
   *
   * This is only allowed on slices up to the splines end. Then it extends the
   * slice as well.
   *
   * @param knotGenerator The knot generator determines the amount (if
   * numSegments < 0) and time stamps of the appended spline knots.
   * @param numSegments the number of segments to be added or negative to
   * activate the knot generator's end condition.
   * @param value the value for the newly relevant control vertices may be
   * nullptr. Then the manifold's default point is used.
   * @return returns the new maximal time.
   */
  time_t appendSegments(KnotGenerator<time_t> &knotGenerator,
                        int numSegments = 1, const point_t *value = nullptr);

  /**
   * @brief remove spline segments from the front until time
   * @param validStart the valid start time in the new spline after the popping.
   * control points that do not contribute to [stamp, _end.getKnot()) will be removed.
   * If stamp >= _end.getKnot(), the spline will be set to the CONSTRUCTING state.
   * @return the number of removed segments.
   */
  int popSegments(const time_t validStart);

  /**
   * Get the number of valid time segments in the slice. Valid is a time
   * segment, in whose interior spline order many basis functions are nonzero.
   * This requires at least spline order -1 many knots before its left hand knot
   * and after its right hand knot.
   * @return the number of valid time segments
   */
  inline int getNumValidTimeSegments() const;

  /**
   * Get the number of relevant control vertices for this slice. Relevant is a
   * control vertex if its value affects the splines value in the valid time
   * segments of the slice.
   * @return the number relevant control vertices
   */
  inline int getNumControlVertices() const;

  /**
   * get the number of knots in this slice
   * @return
   */
  inline size_t getNumKnots() const;

  inline bool isInitialized() const {
    return _state == internal::state::SplineState::EVALUABLE;
  }

  /**
   * @brief get the minimum valid time
   * @return
   */
  inline time_t getMinTime() const;
  /**
   * @brief get the maximum valid time
   * @return
   */
  inline time_t getMaxTime() const;

  inline std::pair<time_t, time_t> getTimeInterval() const {
    return std::pair<time_t, time_t>(getMinTime(), getMaxTime());
  };

  inline SegmentIterator firstRelevantSegment();
  inline SegmentConstIterator firstRelevantSegment() const;
  inline SegmentIterator begin();
  inline SegmentConstIterator begin() const;
  inline SegmentIterator end();
  inline SegmentConstIterator end() const;

  /**
   * @brief computeDiiInto
   * @param segmentIt \f$ [t_i, t_{i+1}) segment \f$
   * @param[out] \f$ D = [0, 1/dt, 0, \cdot, 0;
   * 0, 0, 2/dt, 0, \cdot, 0;
   * \cdot;
   * 0, 0, \cdot, 0, (k-1)/dt;
   * 0, 0, \cdot, 0, 0]\f$
   */
  void computeDiiInto(const SegmentConstIterator &segmentIt,
                      SplineOrderSquareMatrix &D) const;

  /**
   * @brief compute Vi matrix
   * @param segmentIt \f$ [t_i, t_{i+1}) segment \f$
   * @param[out] \f$ V = [1, 1/2, 1/3, \cdot, 1/k;
   * 1/2, 1/3, \cdot, 1/(k+1);
   * \cdot;
   * 1/k, 1/(k+1), \cdot, 1/(2k-1)] \times (t_{i+1} - t_i) \f$
   */
  void computeViInto(SegmentConstIterator segmentIt,
                     SplineOrderSquareMatrix &V) const;

  /**
   * find the greatest knot less or equal to t
   * @param t time
   * @return knot iterator
   */
  inline SegmentIterator getSegmentIterator(const time_t &t);
  inline SegmentConstIterator getSegmentIterator(const time_t &t) const;

  /**
   * @brief clampTime
   * @return the clamped time and a bool indicating if the time is in [splineMinTime, splineMaxTime].
   */
  std::pair<time_t, bool> clampTime(const time_t &t) const;

  template <typename time_t_jet>
  inline SegmentConstIterator getSegmentIteratorJet(const time_t_jet &t) const;

  template <typename time_t_jet>
  std::pair<time_t_jet, bool> clampTimeJet(const time_t_jet &t) const;

  time_t getMinimalDistanceToNeighborKnots(const time_t &t) const;

  /**
   * @brief get the first knot / control vertex which contributes to the given
   * time segment.
   * @param first is the valid time segment
   * @return
   */
  inline SegmentConstIterator
  getFirstRelevantSegmentByLast(const SegmentConstIterator &first) const;
  inline SegmentIterator
  getFirstRelevantSegmentByLast(const SegmentIterator &first);

  inline SegmentConstIterator
  getFirstRelevantSegment(const time_t &t) const;
  inline SegmentIterator
  getFirstRelevantSegment(const time_t &t);

  /**
   * @brief get the used control vertices for evaluting the spline at time interval [begin_time, end_time)
   * @param begin_time
   * @param end_time end_time can be the same as begin_time.
   * @return the first used control vertex, and the one beyond the last used control vertex (exclusive).
   */
  inline std::pair<SegmentIterator, SegmentIterator>
  getRelevantControlVertexRange(const time_t &begin_time, const time_t &end_time);

  inline std::pair<SegmentIterator, SegmentIterator>
  getRelevantControlVertexRange(const time_t &time);

  /**
   * @brief get the used control vertices for evaluting the spline at time interval [begin_time, end_time)
   * @param begin_time
   * @param end_time end_time can be the same as begin_time.
   * @param controlVertices may be not empty. The vertex pointers will be appended.
   * @return the first used control vertex, and the one beyond the last used control vertex (exclusive).
   */
  inline std::pair<SegmentConstIterator, SegmentConstIterator> getRelevantControlVertexPointers(
      const time_t &begin_time, const time_t &end_time,
      std::vector<scalar_t *> &controlVertices);

  inline std::pair<SegmentConstIterator, SegmentConstIterator> getRelevantControlVertexPointers(
      const time_t &time, std::vector<scalar_t *> &controlVertices);

  /**
   * @brief get the control vertices in range.
   * @param range [beg, end)
   * @param controlVertices may be not empty. The vertex pointers will be appended.
   * @return the number of control vertices from the first range.
   */
  inline int getRelevantControlVertexPointers(
      const std::pair<SegmentIterator, SegmentIterator> range,
      std::vector<scalar_t *> &controlVertices);

  /**
   * @brief get the control vertices in range1 and range2.
   * range1 and range2 may overlap.
   * @param range1 [beg1, end1)
   * @param range2 [beg2, end2)
   * @param controlVertices may be not empty. The vertex pointers will be appended.
   * @return the number of nonoverlap control vertices from the first range.
   * In other words, the index of the first control vertex from the second range. 
   */
  inline int getRelevantControlVertexPointers(
      const std::pair<SegmentIterator, SegmentIterator> range1,
      const std::pair<SegmentIterator, SegmentIterator> range2,
      std::vector<scalar_t *> &controlVertices);

  inline void setLocalCoefficientVector(const time_t &t,
                                        const Eigen::VectorXd &coefficients,
                                        int pointSize);

  inline void getLocalCoefficientVector(const time_t &t,
                                        Eigen::VectorXd &coefficients,
                                        int pointSize);

  template <typename TValue, typename TFunctor>
  TValue evalFunctorIntegralNumerically(const time_t &t1, const time_t &t2,
                                        const TFunctor &f,
                                        int numberOfPoints = 100) const;

  template <typename TValue, typename TFunctor>
  inline TValue evalFunctorIntegral(const time_t &t1, const time_t &t2,
                                    const TFunctor &f) const {
    return evalFunctorIntegralNumerically<TValue, TFunctor>(t1, t2, f);
  }

  point_t evalIntegralNumerically(const time_t &t1, const time_t &t2,
                                  int numberOfPoints = 100) const;
  inline point_t evalIntegral(const time_t &t1, const time_t &t2) const {
    return evalIntegralNumerically(t1, t2);
  }
  inline point_t evalI(const time_t &t1, const time_t &t2) const {
    return evalIntegral(t1, t2);
  }

  template <int IMaximalDerivativeOrder>
  class Evaluator : private internal::AssertInitializedSpline<spline_t> {
  public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    /**
     * @brief Evaluator
     * @param spline
     * @param t query time
     * @param parameters parameters of control vertices and other variables.
     * If parameters are provided, Evaluator will use parameters instead of
     * control vertices of spline to compute values and Jacobians of the B spline.
     * @param firstUsedSegment pointer to the segment corresponding to parameters[0] in the spline.
     * @param numVertices number of control vertices in parameters, starting from parameters[0].
     * The number of components in parameters must be no less than numVertices.
     */
    Evaluator(const spline_t &spline, const time_t &t, scalar_t const *const *parameters = NULL,
              SegmentConstIterator firstUsedSegment = SegmentConstIterator(), int numVertices = 0);
    inline std::shared_ptr<VertexRange<scalar_t>> getRange() const;
    SegmentConstIterator getFirstRelevantSegmentIterator() const;
    inline SegmentConstIterator begin() const {
      return getFirstRelevantSegmentIterator();
    }

    SegmentConstIterator getLastRelevantSegmentIterator() const;

    SegmentConstIterator end() const;

    inline time_t getKnot() const { return _ti.getKnot(); }
    inline time_t getTime() const { return _t; }

    inline point_t eval() const;

    /**
     * @brief evaluate the cumulative B spline.
     * @return
     */
    inline point_t evalGeneric() const;

    const duration_t getSegmentLength() const;

    const duration_t getPositionInSegment() const;

    double getRelativePositionInSegment() const;

    const spline_t &getSpline() const;

  protected:
    enum {
      NumberOfPreparedDerivatives =
          (IMaximalDerivativeOrder <= SplineOrder ? IMaximalDerivativeOrder
                                                  : SplineOrder) +
          1
    };
    SplineOrderVector _localBi[NumberOfPreparedDerivatives];
    // TODO optimize : cache results
    mutable SplineOrderVector _tmp;

    const spline_t &_spline;
    const time_t _t;
    const SegmentConstIterator _ti, _firstRelevantControlVertexIt, _end;
    const duration_t _segmentLength;     //! \f$ t_{i+1} - t_i \f$
    const duration_t _positionInSegment; //! \f$ t - t_i \f$
    const double
        _relativePositionInSegment; //! \f$ (t - t_i) / (t_{i+1} - t_i) \f$

    scalar_t const *const *_parameters;  // pointers to control vertices and other variables
    int _firstUsedBlock;  // index of the control vertex in parameters which corresponds to _firstRelevantControlVertexIt
    int _lastUsedBlock;  // index of the control vertex in parameters which corresponds to _ti
    int _numVertexInParameters;  // number of control vertices in _parameters whose first element is a control vertex.

    /**
     * @brief computeEvaluator Vi, the Bi vector integrated in time,
     * \f$V_i =Evaluator M^T \int(U^T) \f$
     * where U is \f$ U = [1, r, r^2, ..., r^{k-1}] \f$ and \f$ r = (t - t_i) /
     * (t_{i+1} - t_i) \f$.
     * @param localVi
     */
    inline void computeLocalViInto(SplineOrderVector &localVi) const;
    inline const SplineOrderVector getLocalBi(int derivativeOrder = 0) const;
    inline const SplineOrderVector
    getLocalCumulativeBi(int derivativeOrder = 0) const;
    /**
     * @brief compute the local Bi vector \f$B = M^T \frac{d^v}{dt^v}(U^T) \f$
     * where U is \f$ U = [1, r, r^2, ..., r^{k-1}] \f$ and \f$ r = (t - t_i) /
     * (t_{i+1} - t_i) \f$, M is the basis matrix following Qin General matrix
     * representation....
     * @param[out] ret
     * @param derivativeOrder v
     */
    inline void computeLocalBiInto(SplineOrderVector &ret,
                                   int derivativeOrder = 0) const;
    /**
     * @brief compute the cumulative Bi vector \f$\widetilde{B} = C M^T
     * \frac{d^v}{dt^v}(U^T) \f$ \f$ \begin{bmatrix}
     * 1 & 1 & \cdots & 1\\
     * 0 & 1 & \cdots & 1\\
     * 0 & 0 & \cdots & 1 \\
     * 0 & 0 & 0 & 1
     * \end{bmatrix} \f$
     * \f$C M^T \f$ is also called the blending matrix.
     * @param ret
     * @param derivativeOrder
     */
    inline void computeLocalCumulativeBiInto(SplineOrderVector &ret,
                                             int derivativeOrder = 0) const;

    /**
     * @brief the workhorse for computeLocalBiInto() two parameters variant.
     * @param localBi the Bi vector computed by computeLocalBiInto().
     * @param ret
     * @param derivativeOrder
     * @param argumentsAreTheSame save the cumulative Bi into localBi?
     */
    inline void computeLocalCumulativeBiInto(
        const SplineOrderVector &localBi, SplineOrderVector &ret,
        int derivativeOrder = 0, bool argumentsAreTheSame = false) const;
    inline int dmul(int i, int derivativeOrder) const;

    /**
     * @brief compute the time derivative of the time vector \f$ U = [1, r, r^2,
     * ..., r^{k-1}] \f$ where \f$ r = (t - t_i) / (t_{i+1} - t_i) \f$
     * @param derivativeOrder
     * @param[out] u
     */
    inline void computeUInto(int derivativeOrder, SplineOrderVector &u) const;
    /**
     * @brief compute the integral of the time vector \f$ U = [1, r, r^2, ...,
     * r^{k-1}] \f$ where \f$ r = (t - t_i) / (t_{i+1} - t_i) \f$.
     * @param[out] \f$ v = [r, r^2 / 2, r^3 / 3, \cdot, r^k/k] \f$
     */
    inline void computeVInto(SplineOrderVector &v) const;

    /**
     * @brief compute the time derivative of the local Bi vector and save into
     * ret, T means template. If BCumulative is true, then the time derivatives
     * of the cumulative Bi vector will be computed. Otherwise, the time
     * derivatives of the ordinary Bi vector will be computed.
     * @param[out] ret
     */
    template <bool BCumulative>
    inline void computeLocalBiIntoT(SplineOrderVector &ret,
                                    int derivativeOrder) const;
    template <bool BCumulative>
    inline const SplineOrderVector getLocalBiT(int derivativeOrder = 0) const;

    // friends:
    template <typename TSpline> friend class BSplineFitter;
    FRIEND_TEST(DiffManifoldBSplineTestSuite, testGetBi);
    FRIEND_TEST(DiffManifoldBSplineTestSuite, testInitialization);
    FRIEND_TEST(DiffManifoldBSplineTestSuite, testAddingSegments);
    FRIEND_TEST(UnitQuaternionBSplineTestSuite,
                evalAngularVelocityAndAcceleration);
  };

  template <int IMaximalDerivativeOrder>
  inline
      typename internal::get_evaluator<spline_t, IMaximalDerivativeOrder>::type
      getEvaluatorAt(
          const time_t &t, scalar_t const *const *parameters = NULL,
          SegmentConstIterator firstUsedSegment = SegmentConstIterator(),
          int numVertices = 0) const;

  template <typename ScalarJet, int IMaximalDerivativeOrder>
  class EvaluatorJet : private internal::AssertInitializedSpline<spline_t> {
  public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    typedef typename Eigen::Matrix<ScalarJet, PointSize, 1> PointJet;
    typedef typename Eigen::Matrix<ScalarJet, Dimension, 1> TangentVectorJet;
    typedef Eigen::Matrix<ScalarJet, SplineOrder, 1> SplineOrderVectorJet;
    typedef Eigen::Matrix<ScalarJet, SplineOrder, SplineOrder>
        SplineOrderSquareMatrixJet;
    typedef Eigen::Matrix<scalar_t, SplineOrder, SplineOrder> basis_matrix_t;
    typedef Eigen::Matrix<ScalarJet, SplineOrder, SplineOrder> basis_matrix_jet;

    /**
     * @brief EvaluatorJet
     * @param spline
     * @param t query time
     * @param parameters parameters of control vertices and other variables.
     * If parameters are provided, Evaluator will use parameters instead of
     * control vertices of spline to compute values and Jacobians of the B spline.
     * @param firstUsedSegment pointer to the segment corresponding to parameters[0] in the spline.
     * @param numVertices number of control vertices in parameters, starting from parameters[0].
     * The number of components in parameters must be no less than numVertices.
     */
    EvaluatorJet(const spline_t &spline, const ScalarJet &t, ScalarJet const *const *parameters,
              SegmentConstIterator firstUsedSegment = SegmentConstIterator(), int numVertices = 0);

    inline std::shared_ptr<VertexRange<ScalarJet>> getRange() const;
    SegmentConstIterator getFirstRelevantSegmentIterator() const;
    inline SegmentConstIterator begin() const {
      return getFirstRelevantSegmentIterator();
    }

    SegmentConstIterator getLastRelevantSegmentIterator() const;

    SegmentConstIterator end() const;

    inline time_t getKnot() const { return _ti.getKnot(); }

    inline PointJet eval() const;

    /**
     * @brief evaluate the cumulative B spline.
     * @return
     */
    inline PointJet evalGeneric() const;

    const duration_t getSegmentLength() const;

    ScalarJet getRelativePositionInSegment() const;

    const spline_t &getSpline() const;

  protected:
    enum {
      NumberOfPreparedDerivatives =
          (IMaximalDerivativeOrder <= SplineOrder ? IMaximalDerivativeOrder
                                                  : SplineOrder) +
          1
    };
    SplineOrderVectorJet _localBi[NumberOfPreparedDerivatives];
    mutable SplineOrderVectorJet _tmp;

    const spline_t &_spline;
    const ScalarJet _t;
    const SegmentConstIterator _ti, _firstRelevantControlVertexIt, _end;
    const duration_t _segmentLength;     //! \f$ t_{i+1} - t_i \f$
    const ScalarJet _positionInSegment; //! \f$ t - t_i \f$
    const ScalarJet _relativePositionInSegment; //! \f$ (t - t_i) / (t_{i+1} - t_i) \f$

    ScalarJet const *const *_parameters;  // pointers to control vertices and other variables
    int _firstUsedBlock;  // index of the control vertex in parameters which corresponds to _firstRelevantControlVertexIt
    int _lastUsedBlock;  // index of the control vertex in parameters which corresponds to _ti
    int _numVertexInParameters;  // number of control vertices in _parameters whose first element is a control vertex.

    /**
     * @brief compuEvaluatorte Vi, the Bi vector integrated in time,
     * \f$V_i =Evaluator M^T \int(U^T) \f$
     * where U is \f$ U = [1, r, r^2, ..., r^{k-1}] \f$ and \f$ r = (t - t_i) /
     * (t_{i+1} - t_i) \f$.
     * @param localVi
     */
    inline void computeLocalViInto(SplineOrderVectorJet &localVi) const;
    inline const SplineOrderVectorJet getLocalBi(int derivativeOrder = 0) const;
    inline const SplineOrderVectorJet
    getLocalCumulativeBi(int derivativeOrder = 0) const;
    /**
     * @brief compute the local Bi vector \f$B = M^T \frac{d^v}{dt^v}(U^T) \f$
     * where U is \f$ U = [1, r, r^2, ..., r^{k-1}] \f$ and \f$ r = (t - t_i) /
     * (t_{i+1} - t_i) \f$, M is the basis matrix following Qin General matrix
     * representation....
     * @param[out] ret
     * @param derivativeOrder v
     */
    inline void computeLocalBiInto(SplineOrderVectorJet &ret,
                                   int derivativeOrder = 0) const;
    /**
     * @brief compute the cumulative Bi vector \f$\widetilde{B} = C M^T
     * \frac{d^v}{dt^v}(U^T) \f$ \f$ \begin{bmatrix}
     * 1 & 1 & \cdots & 1\\
     * 0 & 1 & \cdots & 1\\
     * 0 & 0 & \cdots & 1 \\
     * 0 & 0 & 0 & 1
     * \end{bmatrix} \f$
     * \f$C M^T \f$ is also called the blending matrix.
     * @param ret
     * @param derivativeOrder
     */
    inline void computeLocalCumulativeBiInto(SplineOrderVectorJet &ret,
                                             int derivativeOrder = 0) const;

    /**
     * @brief the workhorse for computeLocalBiInto() two parameters variant.
     * @param localBi the Bi vector computed by computeLocalBiInto().
     * @param ret
     * @param derivativeOrder
     * @param argumentsAreTheSame save the cumulative Bi into localBi?
     */
    inline void computeLocalCumulativeBiInto(
        const SplineOrderVectorJet &localBi, SplineOrderVectorJet &ret,
        int derivativeOrder = 0, bool argumentsAreTheSame = false) const;
    inline int dmul(int i, int derivativeOrder) const;

    /**
     * @brief compute the time derivative of the time vector \f$ U = [1, r, r^2,
     * ..., r^{k-1}] \f$ where \f$ r = (t - t_i) / (t_{i+1} - t_i) \f$
     * @param derivativeOrder
     * @param[out] u
     */
    inline void computeUInto(int derivativeOrder, SplineOrderVectorJet &u) const;
    /**
     * @brief compute the integral of the time vector \f$ U = [1, r, r^2, ...,
     * r^{k-1}] \f$ where \f$ r = (t - t_i) / (t_{i+1} - t_i) \f$.
     * @param[out] \f$ v = [r, r^2 / 2, r^3 / 3, \cdot, r^k/k] \f$
     */
    inline void computeVInto(SplineOrderVectorJet &v) const;

    /**
     * @brief compute the time derivative of the local Bi vector and save into
     * ret, T means template. If BCumulative is true, then the time derivatives
     * of the cumulative Bi vector will be computed. Otherwise, the time
     * derivatives of the ordinary Bi vector will be computed.
     * @param[out] ret
     */
    template <bool BCumulative>
    inline void computeLocalBiIntoT(SplineOrderVectorJet &ret,
                                    int derivativeOrder) const;
    template <bool BCumulative>
    inline const SplineOrderVectorJet getLocalBiT(int derivativeOrder = 0) const;
  };

  template <typename ScalarJet, int IMaximalDerivativeOrder>
  inline typename internal::get_evaluator_jet<spline_t, ScalarJet, IMaximalDerivativeOrder>::type
      getEvaluatorJetAt(
          const ScalarJet &t, ScalarJet const *const *parameters,
          SegmentConstIterator firstUsedSegment = SegmentConstIterator(),
          int numVertices = 0) const;

protected:
  typedef typename knot_arithmetics::UniformTimeCalculator<TimePolicy>
      UniformTimeCalculator;

  TConfigurationDerived _configuration;
  enum internal::state::SplineState _state;
  manifold_t _manifold;
  std::shared_ptr<segment_map_t>
      _segments; //! Time segments, i.e., an ordered sequence of knots with
                 //! attributes like basis matrices.
  SegmentIterator _begin; //! The left knot of the first valid time segment
  //! The right knot of the last valid time segment.
  //! Its control point does not contribute to the spline in the valid time interval.
  SegmentIterator _end;
  SegmentIterator _firstRelevantSegment; //! The first time segment

  inline const spline_t &getDerived() const {
    return *static_cast<const spline_t *>(this);
  }
  inline spline_t &getDerived() { return *static_cast<spline_t *>(this); }

  inline segment_map_t &getSegmentMap();
  inline const segment_map_t &getSegmentMap() const;

  inline internal::state::SplineState getState() const { return _state; }
  inline void setState(internal::state::SplineState state) { _state = state; }

  inline void assertEvaluable() const;
  inline void assertConstructing() const;

  /**
   * compute duration
   * @param from
   * @param till
   * @return till - from
   */
  inline static duration_t computeDuration(time_t from, time_t till);

  /**
   * divide durations
   * @param a
   * @param b
   * @return a/b
   */
  inline static double divideDurations(duration_t a, duration_t b);

  inline static double getDurationAsDouble(duration_t d);

  void initializeBasisMatrices();
  void initializeBasisMatrices(SegmentMapIterator startKnotIt,
                               SegmentMapIterator startBasisMatrixIt);

  segment_data_t createSegmentData(const time_t &time,
                                   const point_t &point) const;

  Eigen::MatrixXd M(int k, const std::deque<time_t> &knots);

  static double d_0(int k, int i, int j, const std::deque<time_t> &knots);
  static double d_1(int k, int i, int j, const std::deque<time_t> &knots);

  inline duration_t
  computeSegmentLength(SegmentMapConstIterator segmentIt) const;
  inline static void computeLocalViInto(const SplineOrderVector &v,
                                        SplineOrderVector &localVi,
                                        const SegmentMapConstIterator &it);

  // friends:
  template <int IMaximalDerivativeOrder> friend class Evaluator;
  friend class internal::AssertInitializedSpline<spline_t>;
  template <typename TSpline> friend class BSplineFitter;

private:
  void initIterators();
};
} // namespace bsplines

#include "implementation/DiffManifoldBSplineImpl.hpp"

#endif /* RIEMANNIANBSPLINE_HPP_ */
