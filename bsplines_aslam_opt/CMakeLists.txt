cmake_minimum_required(VERSION 3.0)
project(bsplines_aslam_opt VERSION 1.0.0)

find_package(catkin_simple REQUIRED)

catkin_simple(ALL_DEPS_REQUIRED)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra")
if("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
  # deprecated-register warnings are cause by old Eigen versions
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-deprecated-register")
endif()

list(APPEND CMAKE_MODULE_PATH 
     "${CMAKE_CURRENT_SOURCE_DIR}/../bsplines_ceres/cmake")

# enable C++11 support
if(CMAKE_VERSION VERSION_LESS "3.1")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11")
else()
  set(CMAKE_CXX_STANDARD 17)
endif()

# cs_add_library(${PROJECT_NAME}
#   src/okvis/Map.cpp
#   src/okvis/MarginalizationError.cpp
#   src/pose_manifold.cpp
#   src/SO3RelMotion.cpp
#   src/vio/derivedLinePatterns.cpp
#   src/vio/CsvReader.cpp
#   src/vio/VimapContainer.cpp
#   src/vio/utils.cpp
# )

find_package(Eigen3 REQUIRED)
find_package(Glog REQUIRED)
# find_package(SUITESPARSE REQUIRED)
find_package(Ceres 2.0 REQUIRED)

# target_link_libraries(${PROJECT_NAME} ${SUITESPARSE_LIBRARIES} ${GLOG_LIBRARY} ${CERES_LIBRARIES})

cs_add_executable(visual_inertial_calib
  src/visual_inertial_calib.cpp)

target_include_directories(visual_inertial_calib PUBLIC ${EIGEN3_INCLUDE_DIR})
target_link_libraries(visual_inertial_calib ${GLOG_LIBRARY})

if(CATKIN_ENABLE_TESTING)
  catkin_add_gtest(${PROJECT_NAME}_tests
    test/robust_curve_fitting.cc
    test/test_main.cpp
  )
  if(TARGET ${PROJECT_NAME}_tests)
    target_link_libraries(${PROJECT_NAME}_tests ${catkin_LIBRARIES} ${GLOG_LIBRARY} ${CERES_LIBRARIES})
  endif()
endif()
cs_install()
cs_export()
