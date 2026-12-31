cmake_minimum_required(VERSION 3.21)
project(arrayviews VERSION 0.1.0 LANGUAGES CXX)
include(GNUInstallDirs)

add_library(arrayviews INTERFACE)
add_library(arrayviews::arrayviews ALIAS arrayviews)
target_compile_features(arrayviews INTERFACE cxx_std_20)
target_include_directories(arrayviews INTERFACE
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")

install(DIRECTORY include/arrayviews DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/arrayviews)
install(TARGETS arrayviews EXPORT arrayviews)
install(EXPORT arrayviews NAMESPACE arrayviews:: FILE arrayviewsConfig.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/arrayviews)

if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
    if(BUILD_TESTING)
        foreach(name dense sparse selection ranges)
            add_executable(test_${name} tests/${name}.cc)
            target_link_libraries(test_${name} PRIVATE arrayviews)
            add_test(NAME ${name} COMMAND test_${name})
        endforeach()
        add_executable(slices examples/slices.cc)
        target_link_libraries(slices PRIVATE arrayviews)
        add_test(NAME slices COMMAND slices)
    endif()
endif()
