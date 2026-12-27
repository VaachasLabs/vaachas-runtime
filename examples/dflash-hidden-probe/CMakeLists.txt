set(TARGET llama-dflash-hidden-probe)
add_executable(${TARGET} dflash-hidden-probe.cpp)
target_link_libraries(${TARGET} PRIVATE llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
