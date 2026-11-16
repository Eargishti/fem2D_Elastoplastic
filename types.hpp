#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>
#include <tuple>
#include <optional>
#include <functional>
#include <stdexcept>
#include <concepts>


template<typename Func, typename... Args> 
struct DeferredFuncStore {
	static_assert((!std::is_reference_v<Args> && ...), 
	        "DeferredFuncStore cannot safely store reference types. use values or pointers.");
	private:
//	    std::tuple<Args...> stored_args;

		std::optional<std::tuple<Args...>> stored_args;
	
	public:
	    Func _Func;
	
	    DeferredFuncStore(Func func)
	        : _Func(std::move(func)) {
                if constexpr (sizeof...(Args) == 0)
                    stored_args.emplace();
            }

		void SetArguments(Args... args) {
    stored_args.emplace(std::move(args)...);
}
	
	  //void SetArguments(Args... args) {
	  //      stored_args = std::tuple<Args...>(std::move(args)...);
	  //  }
	
	    decltype(auto) execute() {
	        if (!stored_args)
                throw std::logic_error("Deferred function arguments have not been set.");
	        return std::apply(_Func, *stored_args);
	    }
};




template<typename FuncPtr> 
struct DeferredFuncStore<FuncPtr, void> {
public:
    FuncPtr _Func;
    DeferredFuncStore(FuncPtr func) : _Func(std::move(func)){}

    decltype(auto) execute() {
        return _Func();
    }
};




template<typename T> struct function_traits_impl;

template<typename R, typename... Args>
struct function_traits_impl<R(*)(Args...)>{
	using full_signature = R(Args...);
	using return_type = R;
	using argument_list = std::tuple<Args...>;
	static constexpr std::size_t n_args = sizeof...(Args);

};

template<typename R>
struct function_traits_impl<R(*)(void)>{
    using return_type = R;
    using argument_list = std::tuple<>; 
    static constexpr std::size_t n_args = 0;
};



template<typename T>
using function_traits = function_traits_impl<std::decay_t<T>>;

template<typename FuncType, typename Tuple>
struct make_deferred_store_impl;


template<typename FuncType, typename... Args>
struct make_deferred_store_impl<FuncType, std::tuple<Args...>> {
	using type = DeferredFuncStore<FuncType, Args...>;
};

template<typename FuncPtr>
using MakeDeferredStore = typename make_deferred_store_impl<
	FuncPtr,
	typename function_traits<FuncPtr>::argument_list>::type;






#if defined(__NVCC__) || defined(__CUDACC__) || defined(__NVIDIA_CUDA__)
    #ifndef CL_TARGET_OPENCL_VERSION
        #define CL_TARGET_OPENCL_VERSION 120
    #endif
#else
    #ifndef CL_TARGET_OPENCL_VERSION
        // Default to a higher version like 200 or 300 for non-NVIDIA platforms if desired
        #define CL_TARGET_OPENCL_VERSION 300 
    #endif
#endif




#ifdef __APPLE__
    #include <OpenCL/opencl.h>
#else
    #include <CL/cl.h>
#endif

#if defined(CL_VERSION_2_0) || defined(CL_VERSION_3_0)
    #define HAS_SVM_COMPILE_TIME 1
#else
    #define HAS_SVM_COMPILE_TIME 0
#endif



#define FEM_USE_DOUBLE 1

#if FEM_USE_DOUBLE
using scalar = double;
#define FEM_OPENCL_BUILD_OPTIONS "-DUSE_DOUBLE"
#else
using scalar = float;
#define FEM_OPENCL_BUILD_OPTIONS ""
#endif

#define SCALAR


// BE SURE BOTH MATCH!!!!!!!!!!!!!
using index_t = int;

#define KERNEL_TYPES "typedef int index_t;\n"
