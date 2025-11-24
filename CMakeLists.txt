cmake_minimum_required(VERSION 4.0)
project(percolation)

set(CMAKE_CXX_STANDARD 20)

find_package( OpenCV REQUIRED )
include_directories( ${OpenCV_INCLUDE_DIRS} )

find_package(OpenMP)

add_executable(percolation main.cpp
        percolation.cpp
        percolation.h)
target_link_libraries( percolation ${OpenCV_LIBS} OpenMP::OpenMP_CXX)