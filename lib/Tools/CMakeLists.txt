add_triton_library(TritonTools
  GenericSwizzling.cpp
  GenericSwizzlingMixedRadix.cpp
  LayoutUtils.cpp
  LinearLayout.cpp
  LinearLayoutMixedRadix.cpp
  LLVMOptions.cpp
  PluginUtils.cpp
  TimeTrace.cpp

  DEPENDS

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRLLVMDialect
  MLIRPass
  MLIRPluginsLib
  f2reduce
)
