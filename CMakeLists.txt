cmake_minimum_required(VERSION 3.20)
project(otstress LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(OTSTRESS_WERROR "Treat compiler warnings as errors" OFF)
option(OTSTRESS_SANITIZE "Build with address and undefined-behaviour sanitizers" OFF)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_core cpp/bindings.cpp cpp/solver.cpp cpp/bootstrap.cpp)

if(MSVC)
  target_compile_options(_core PRIVATE /W4)
  if(OTSTRESS_WERROR)
    target_compile_options(_core PRIVATE /WX)
  endif()
else()
  target_compile_options(_core PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
  if(OTSTRESS_WERROR)
    target_compile_options(_core PRIVATE -Werror)
  endif()
  if(OTSTRESS_SANITIZE)
    target_compile_options(_core PRIVATE -fsanitize=address,undefined -fno-sanitize-recover=undefined -g)
    target_link_options(_core PRIVATE -fsanitize=address,undefined)
  endif()
endif()

install(TARGETS _core LIBRARY DESTINATION otstress RUNTIME DESTINATION otstress)
