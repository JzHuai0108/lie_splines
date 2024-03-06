cmake_minimum_required(VERSION 3.0)
project(bsplines VERSION 1.0.0)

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
  src/BSpline.cpp
  src/BSplinePose.cpp
)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../sparse_block_matrix/cmake")

find_package(Eigen3 REQUIRED)
find_package(SUITESPARSE REQUIRED)

target_include_directories(${PROJECT_NAME} PUBLIC ${SUITESPARSE_LIBRARY_DIRS}
                        ${EIGEN3_INCLUDE_DIR})
target_link_libraries(${PROJECT_NAME} ${SUITESPARSE_LIBRARIES})

if(CATKIN_ENABLE_TESTING)
  catkin_add_gtest(${PROJECT_NAME}_tests
    test/BSplinePoseTests.cpp
    test/DiffManifoldBSplineTests.cpp
    test/EigenTests.cpp
    test/KnotArithmeticsTests.cpp
    test/SO3BSplineTests.cpp
    test/SO3UBSplineTests.cpp
    test/RotationalKinematicsTests.cpp
    test/SplineTests.cpp
    test/SO3Tests.cpp
    test/TimePolicyTests.cpp
    test/test_main.cpp
  )
  if(TARGET ${PROJECT_NAME}_tests)
    target_link_libraries(${PROJECT_NAME}_tests ${PROJECT_NAME})
  endif()
endif()

cs_install()
cs_export()
