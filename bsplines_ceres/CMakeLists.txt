cmake_minimum_required(VERSION 3.0)
project(bsplines_ceres VERSION 1.0.0)

find_package(catkin_simple REQUIRED)

catkin_simple(ALL_DEPS_REQUIRED)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra")
if("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
  # deprecated-register warnings are cause by old Eigen versions
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-deprecated-register")
endif()

# enable C++11 support
if(CMAKE_VERSION VERSION_LESS "3.1")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11")
else()
  set(CMAKE_CXX_STANDARD 17)
endif()

cs_add_library(${PROJECT_NAME}
  src/okvis/Map.cpp
  src/okvis/MarginalizationError.cpp
  src/pose_manifold.cpp
  src/SO3RelMotion.cpp
  src/vio/derivedLinePatterns.cpp
  src/vio/CsvReader.cpp
  src/vio/VimapContainer.cpp
  src/vio/utils.cpp
)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake"
     "${CMAKE_CURRENT_SOURCE_DIR}/../sparse_block_matrix/cmake")

find_package(Eigen3 REQUIRED)
find_package(Glog REQUIRED)
find_package(SUITESPARSE REQUIRED)
find_package(Ceres 2.0 REQUIRED)

target_include_directories(${PROJECT_NAME} PUBLIC ${SUITESPARSE_LIBRARY_DIRS} ${EIGEN3_INCLUDE_DIR})
target_link_libraries(${PROJECT_NAME} ${SUITESPARSE_LIBRARIES} ${GLOG_LIBRARY} ${CERES_LIBRARIES})

cs_add_executable(sample_imu
  src/apps/SampleImu.cpp)
target_link_libraries(sample_imu ${PROJECT_NAME})

cs_add_executable(se3_fitting
  src/apps/se3_fitting.cpp)
target_link_libraries(se3_fitting ${PROJECT_NAME})

cs_add_executable(calib_radar_extrinsics
  src/apps/calib_radar_extrinsics.cpp)
target_link_libraries(calib_radar_extrinsics ${PROJECT_NAME})

cs_add_executable(basalt_eval_lie_spline
  src/apps/basalt_eval_lie_spline.cpp)
target_link_libraries(basalt_eval_lie_spline ${PROJECT_NAME})

include(./cmake/sanitizers.cmake)

if(CATKIN_ENABLE_TESTING)
  catkin_add_gtest(${PROJECT_NAME}_tests
    test/EuclideanBSplineCeresTests.cpp
    test/SO3BSplineCeresTests.cpp
    test/PriorFactorTests.cpp
    test/ReprojectionErrorTests.cpp
    test/QuaternionAlgebra.cpp
    test/test_main.cpp
  )
  if(TARGET ${PROJECT_NAME}_tests)
    target_link_libraries(${PROJECT_NAME}_tests ${catkin_LIBRARIES} ${PROJECT_NAME} ${GLOG_LIBRARY})
  endif()
endif()
cs_install()
cs_export()
