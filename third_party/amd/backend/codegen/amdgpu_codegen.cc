#include "LLVMABIGuard.h"

#include "AnchorLDSBases.h"
#include "DAGBuilder.h"
#include "LLVMPasses.h"
#include "MFMASchedule.h"
#include "triton/Tools/LLVMOptions.h"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/ScopedNoAliasAA.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/CodeGen/MIRParser/MIRParser.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassTimingInfo.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/InitializePasses.h"
#include "llvm/Linker/Linker.h"
#include "llvm/MC/MCAsmBackend.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCCodeEmitter.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCObjectFileInfo.h"
#include "llvm/MC/MCObjectWriter.h"
#include "llvm/MC/MCParser/MCAsmParser.h"
#include "llvm/MC/MCParser/MCTargetAsmParser.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCTargetOptions.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/PassRegistry.h"
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/StandardInstrumentations.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Parallel.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/Threading.h"
#include "llvm/Support/Timer.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Transforms/IPO/AlwaysInliner.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Instrumentation/AddressSanitizer.h"
#include "llvm/Transforms/Scalar.h"

#ifdef TRITON_AMD_HAS_LLD
#include "lld/Common/Driver.h"
#endif

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <array>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef TRITON_AMD_HAS_LLD
LLD_HAS_DRIVER(elf)
#endif

#if defined(_WIN32)
#define TRITON_AMD_EXPORT __declspec(dllexport)
#else
#define TRITON_AMD_EXPORT __attribute__((visibility("default")))
#endif

namespace {

using mlir::triton::tools::ScopedLLVMOptions;

constexpr uint32_t codegenABIVersion = 3;

struct CodegenOptions {
  uint32_t abiVersion;
  const char *triple;
  const char *processor;
  const char *features;
  const char *abi;
  const char *flags;
  const char *disabledPasses;
  uint8_t enableFPFusion;
  uint8_t disableOptimization;
  uint8_t canonicalizeGEP;
  uint8_t dumpIR;
  uint8_t enableTiming;
  // Read only by triton_amdgpu_translate_mir_to_asm.
  uint8_t enableMISched;
  uint8_t emitObject;
};

// Read only by triton_amdgpu_optimize_module. Lists are newline-separated.
struct ModuleOptions {
  // Device-library bitcode files to link, keeping only what the kernel needs.
  const char *externLibraries;
  // `name=value` or bare `name` attributes set on the kernel after linking and
  // again after optimization, so they win over attributes LLVM infers.
  const char *kernelAttributes;
  // Recorded in llvm.ident with this LLVM's version when nonempty.
  const char *tritonVersion;
  uint8_t disableSLPVectorizer;
  uint8_t disableVectorCombine;
  uint8_t enableAddressSanitizer;
  // Sets amdgpu-expert-scheduling-mode on every defined function after
  // linking, so device-library definitions are covered as well.
  uint8_t expertSchedulingMode;
  // Anchors large-constant LDS accesses (anchor_lds_bases).
  uint8_t anchorLDSBases;
  // Runs the opt-in MFMA scheduler on the kernel (gfx942 and gfx950 only).
  uint8_t mfmaSchedule;
};

std::once_flag targetInitialization;

char *copyString(llvm::StringRef value) {
  auto *result = static_cast<char *>(std::malloc(value.size() + 1));
  if (!result)
    return nullptr;
  std::memcpy(result, value.data(), value.size());
  result[value.size()] = '\0';
  return result;
}

int fail(const std::string &message, char **error) {
  if (error)
    *error = copyString(message);
  return 1;
}

void initializeTarget() {
  LLVMInitializeAMDGPUTargetInfo();
  LLVMInitializeAMDGPUTarget();
  LLVMInitializeAMDGPUTargetMC();
  LLVMInitializeAMDGPUAsmParser();
  LLVMInitializeAMDGPUAsmPrinter();

  llvm::PassRegistry &registry = *llvm::PassRegistry::getPassRegistry();
  llvm::initializeCore(registry);
  llvm::initializeCodeGen(registry);
  llvm::initializeLoopStrengthReducePass(registry);
  llvm::initializePostInlineEntryExitInstrumenterPass(registry);
  llvm::initializeUnreachableBlockElimLegacyPassPass(registry);
  llvm::initializeConstantHoistingLegacyPassPass(registry);
  llvm::initializeScalarOpts(registry);
  llvm::initializeIPO(registry);
  llvm::initializeVectorization(registry);
  llvm::initializeScalarizeMaskedMemIntrinLegacyPassPass(registry);
  llvm::initializeTransformUtils(registry);

  llvm::parallel::strategy = llvm::hardware_concurrency(1);
}

void enableFPContraction(llvm::Module &module) {
  for (llvm::Function &function : module)
    for (llvm::Instruction &instruction : llvm::instructions(function))
      if (instruction.getOpcode() == llvm::Instruction::FAdd ||
          instruction.getOpcode() == llvm::Instruction::FSub ||
          instruction.getOpcode() == llvm::Instruction::FMul)
        instruction.setHasAllowContract(true);
}

int validateOptions(const CodegenOptions *options, char **error) {
  if (options->abiVersion != codegenABIVersion)
    return fail("incompatible AMD code-generation ABI", error);
  if (!options->triple || !options->processor || !options->features ||
      !options->abi)
    return fail("incomplete AMD code-generation target options", error);
  return 0;
}

std::vector<ScopedLLVMOptions::Setting>
collectOptionSettings(const CodegenOptions *options) {
  std::vector<ScopedLLVMOptions::Setting> settings;
  if (options->dumpIR)
    settings.emplace_back("print-after-all", "true");
  if (options->enableTiming) {
    settings.emplace_back("time-passes", "true");
    settings.emplace_back("time-passes-per-run", "true");
  }

  if (options->flags && options->flags[0]) {
    llvm::SmallVector<llvm::StringRef, 4> flags;
    llvm::StringRef(options->flags).split(flags, ',');
    for (llvm::StringRef flag : flags) {
      if (flag.empty())
        continue;
      auto [name, value] = flag.split('=');
      if (name.empty())
        continue;
      settings.emplace_back(name.str(),
                            name.size() == flag.size() ? "true" : value.str());
    }
  }

  if (options->disabledPasses && options->disabledPasses[0]) {
    llvm::SmallVector<llvm::StringRef, 4> disabledPasses;
    llvm::StringRef(options->disabledPasses).split(disabledPasses, ',');
    for (llvm::StringRef pass : disabledPasses)
      if (!pass.empty())
        settings.emplace_back(pass.str(), "true");
  }
  return settings;
}

// This LLVM reads most analysis, pass and codegen options (InstCombine, the
// PassBuilder pipeline switches, LSR, ...) from the LLVMContext rather than
// from cl::opt, and ScopedLLVMOptions only sets cl::opt and the process-wide
// copies. Parse every setting that is not a cl::opt into the context as well.
// The cl::opts are skipped because concurrent compilations sharing the scope
// would race setting them again. Unknown names stay ignored, as in
// ScopedLLVMOptions.
void applyContextOptions(
    llvm::LLVMContext &context,
    const std::vector<ScopedLLVMOptions::Setting> &settings) {
  static std::mutex parseMutex;
  std::lock_guard<std::mutex> lock(parseMutex);
  const auto &registered = llvm::cl::getRegisteredOptions();
  for (const auto &[name, value] : settings) {
    if (registered.contains(name))
      continue;
    std::string argument = "--" + name + "=" + value;
    const char *argv[] = {"triton", argument.c_str()};
    std::string diagnostics;
    llvm::raw_string_ostream stream(diagnostics);
    (void)llvm::cl::parseCommandLineOptions(context.getLibraryOptions(), argv,
                                            "", &stream);
  }
}

std::unique_ptr<llvm::TargetMachine>
createTargetMachine(llvm::Module &module, const CodegenOptions *options,
                    char **error) {
  module.setTargetTriple(llvm::Triple(options->triple));
  std::string targetError;
  const llvm::Target *target =
      llvm::TargetRegistry::lookupTarget(module.getTargetTriple(), targetError);
  if (!target) {
    fail(targetError, error);
    return nullptr;
  }

  llvm::TargetOptions targetOptions;
  targetOptions.TrapUnreachable = true;
  targetOptions.MCOptions.AsmVerbose = true;
  targetOptions.MCOptions.PreserveAsmComments = true;
  targetOptions.MCOptions.ABIName = options->abi;

  std::unique_ptr<llvm::TargetMachine> machine(target->createTargetMachine(
      module.getTargetTriple(), options->processor, options->features,
      targetOptions, llvm::Reloc::PIC_, std::nullopt,
      options->disableOptimization ? llvm::CodeGenOptLevel::None
                                   : llvm::CodeGenOptLevel::Aggressive));
  if (!machine) {
    fail("failed to create AMD target machine", error);
    return nullptr;
  }
  module.setDataLayout(machine->createDataLayout());
  return machine;
}

// Parse `llvmIR` and run the prologue every AMDGCN pipeline shares.
//
// triton_amdgpu_compile and triton_amdgpu_translate_to_mir must keep sharing
// it: a prologue that drifts reintroduces the very gap between dumped MIR and
// shipped code that dumping from this library exists to close.
//
// `settings` is installed here, not by the caller, because the parse reads them
// and ScopedLLVMOptions scopes cannot nest.
int prepareModule(const char *llvmIR, size_t llvmIRSize,
                  const CodegenOptions *options,
                  const std::vector<ScopedLLVMOptions::Setting> &settings,
                  llvm::LLVMContext &context,
                  std::unique_ptr<llvm::Module> &module,
                  std::optional<ScopedLLVMOptions> &optionScope,
                  std::unique_ptr<llvm::TargetMachine> &machine, char **error) {
  optionScope.emplace(settings);
  applyContextOptions(context, settings);

  llvm::SMDiagnostic diagnostic;
  auto buffer = llvm::MemoryBuffer::getMemBuffer(
      llvm::StringRef(llvmIR, llvmIRSize), "triton-amd-codegen", false);
  module = llvm::parseIR(buffer->getMemBufferRef(), diagnostic, context);
  if (!module) {
    std::string message;
    llvm::raw_string_ostream stream(message);
    diagnostic.print("triton-amd-codegen", stream);
    return fail(message, error);
  }

  // LLVM no longer supports globally enabling FP contraction through
  // TargetOptions. Preserve enableFPFusion by expressing that permission on
  // the operations consumed by the independently pinned code generator.
  if (options->enableFPFusion)
    enableFPContraction(*module);

  machine = createTargetMachine(*module, options, error);
  if (!machine)
    return 1;

  for (llvm::Function &function : module->functions())
    if (!function.hasFnAttribute(llvm::Attribute::NoInline))
      function.addFnAttr(llvm::Attribute::AlwaysInline);

  llvm::legacy::PassManager inlinePasses;
  inlinePasses.add(llvm::createTargetTransformInfoWrapperPass(
      machine->getTargetIRAnalysis()));
  inlinePasses.add(llvm::createAlwaysInlinerLegacyPass());
  inlinePasses.add(llvm::createVerifierPass());

  inlinePasses.run(*module);

  if (options->canonicalizeGEP && !options->disableOptimization) {
    llvm::legacy::PassManager cleanup;
    cleanup.add(llvm::createTargetTransformInfoWrapperPass(
        machine->getTargetIRAnalysis()));
    cleanup.add(llvm::createSeparateConstOffsetFromGEPPass());
    cleanup.add(llvm::createEarlyCSEPass());
    cleanup.run(*module);
  }

  return 0;
}

// Hand `value` back to the caller through a malloc'd buffer it frees with
// triton_amdgpu_free.
int publish(llvm::StringRef value, char **out, size_t *outSize,
            const char *what, char **error) {
  *out = copyString(value);
  if (!*out)
    return fail(std::string("failed to allocate ") + what, error);
  *outSize = value.size();
  return 0;
}


llvm::SmallVector<llvm::StringRef, 8> splitLines(const char *list) {
  llvm::SmallVector<llvm::StringRef, 8> entries;
  if (list && list[0])
    llvm::StringRef(list).split(entries, '\n', -1, /*KeepEmpty=*/false);
  return entries;
}

// The kernel is the only defined function with external linkage; device
// libraries and instrumentation helpers are internal.
llvm::Function *findKernel(llvm::Module &module) {
  for (llvm::Function &function : module)
    if (!function.isDeclaration() && function.hasExternalLinkage())
      return &function;
  return nullptr;
}

void setKernelAttributes(llvm::Function &kernel, const char *attributes) {
  for (llvm::StringRef entry : splitLines(attributes)) {
    auto [name, value] = entry.split('=');
    kernel.removeFnAttr(name);
    if (value.empty())
      kernel.addFnAttr(name);
    else
      kernel.addFnAttr(name, value);
  }
}

int linkExternLibraries(llvm::Module &module, const char *libraries,
                        char **error) {
  llvm::SmallVector<llvm::StringRef, 8> paths = splitLines(libraries);
  if (paths.empty())
    return 0;
  llvm::Linker linker(module);
  for (llvm::StringRef path : paths) {
    llvm::SMDiagnostic diagnostic;
    std::unique_ptr<llvm::Module> library =
        llvm::parseIRFile(path, diagnostic, module.getContext());
    if (!library)
      return fail("failed to parse library at " + path.str(), error);
    library->setTargetTriple(module.getTargetTriple());
    library->setDataLayout(module.getDataLayout());

    std::unordered_set<std::string> definitions;
    for (llvm::Function &function : library->functions())
      if (!function.isDeclaration())
        definitions.insert(function.getName().str());

    if (linker.linkInModule(std::move(library),
                            llvm::Linker::Flags::LinkOnlyNeeded))
      return fail("failed to link library at " + path.str(), error);

    // Backends treat external linkage as the mark of a kernel.
    for (llvm::Function &function : module.functions())
      if (definitions.count(function.getName().str()))
        function.setLinkage(llvm::GlobalValue::InternalLinkage);
  }
  return 0;
}

// The O3 pipeline Triton's core library runs for NVIDIA, on this LLVM.
void runOptimizationPipeline(llvm::Module &module, llvm::TargetMachine &machine,
                             const ModuleOptions *moduleOptions, bool dumpIR) {
  llvm::LoopAnalysisManager loopAnalyses;
  llvm::FunctionAnalysisManager functionAnalyses;
  llvm::CGSCCAnalysisManager sccAnalyses;
  llvm::ModuleAnalysisManager moduleAnalyses;

  llvm::PassInstrumentationCallbacks callbacks;
  llvm::StandardInstrumentations instrumentations(module.getContext(),
                                                  /*DebugLogging=*/true);
  bool instrument = false;
  if (moduleOptions->disableVectorCombine) {
    // VectorCombinePass::name() is the C++ class name, not "vector-combine".
    callbacks.registerShouldRunOptionalPassCallback(
        [](llvm::StringRef passName, llvm::IRUnitRef) {
          return passName != "VectorCombinePass";
        });
    instrument = true;
  }
  if (dumpIR) {
    instrumentations.registerCallbacks(callbacks, &moduleAnalyses);
    instrument = true;
  }

  llvm::PipelineTuningOptions tuning;
  tuning.LoopUnrolling = true;
  tuning.LoopInterleaving = true;
  tuning.LoopVectorization = true;
  tuning.SLPVectorization = !moduleOptions->disableSLPVectorizer;

  llvm::PassBuilder builder(module.getContext(), &machine, tuning, std::nullopt,
                            instrument ? &callbacks : nullptr);
  builder.registerModuleAnalyses(moduleAnalyses);
  builder.registerCGSCCAnalyses(sccAnalyses);
  builder.registerFunctionAnalyses(functionAnalyses);
  builder.registerLoopAnalyses(loopAnalyses);
  builder.crossRegisterProxies(loopAnalyses, functionAnalyses, sccAnalyses,
                               moduleAnalyses);
  builder.registerVectorizerStartEPCallback(
      [](llvm::FunctionPassManager &passes, llvm::OptimizationLevel) {
        // Triton emits large structs of scalars; splitting their phis first
        // keeps them from pessimising the passes that follow.
        passes.addPass(llvm::BreakStructPhiNodesPass());
        passes.addPass(llvm::InstCombinePass());
      });

  llvm::ModulePassManager passes;
  if (moduleOptions->enableAddressSanitizer)
    passes.addPass(llvm::AddressSanitizerPass(llvm::AddressSanitizerOptions()));
  passes.addPass(
      builder.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3));
  passes.run(module, moduleAnalyses);
}

void addVersionInfo(llvm::Module &module, llvm::StringRef tritonVersion) {
  llvm::LLVMContext &context = module.getContext();
  // llvm.ident, so the versions also appear in the assembly.
  llvm::NamedMDNode *ident = module.getOrInsertNamedMetadata("llvm.ident");
  auto add = [&](const llvm::Twine &text) {
    ident->addOperand(
        llvm::MDNode::get(context, {llvm::MDString::get(context, text.str())}));
  };
  add("Triton version " + tritonVersion);
  add(llvm::Twine("LLVM version " LLVM_VERSION_STRING " (") +
      TRITON_AMD_LLVM_REVISION + ")");
}

void disablePrintInlining(llvm::Module &module) {
  // Inlining printf slows compilation down significantly.
  for (llvm::Function &function : module.functions())
    if (function.hasName() &&
        (function.getName().starts_with("__ockl_fprintf") ||
         function.getName().starts_with("__ockl_printf")))
      function.addFnAttr(llvm::Attribute::NoInline);
}
} // namespace

extern "C" void triton_amdgpu_free(void *pointer);

namespace {

// Drain the -time-passes report enableTiming asked for. LLVM accumulates into
// process-global timers, so an entry point that sets the option and does not
// drain it leaks its numbers into whoever reports next.
void reportTimings(const CodegenOptions *options) {
  if (!options->enableTiming)
    return;
  llvm::SmallString<0> timings;
  llvm::raw_svector_ostream stream(timings);
  llvm::reportAndResetTimings(&stream);
  llvm::dbgs() << stream.str();
}

} // namespace

extern "C" TRITON_AMD_EXPORT int
triton_amdgpu_compile(const char *llvmIR, size_t llvmIRSize,
                      const CodegenOptions *options, char **amdgcn,
                      size_t *amdgcnSize, char **error) {
  if (error)
    *error = nullptr;
  if (amdgcn)
    *amdgcn = nullptr;
  if (amdgcnSize)
    *amdgcnSize = 0;

  if (!llvmIR || !options || !amdgcn || !amdgcnSize)
    return fail("invalid AMD code-generation arguments", error);
  if (int status = validateOptions(options, error))
    return status;

  std::call_once(targetInitialization, initializeTarget);

  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module;
  std::optional<ScopedLLVMOptions> optionScope;
  std::unique_ptr<llvm::TargetMachine> machine;
  if (int status = prepareModule(llvmIR, llvmIRSize, options,
                                 collectOptionSettings(options), context,
                                 module, optionScope, machine, error))
    return status;

  std::string assembly;
  {
    llvm::raw_string_ostream output(assembly);
    llvm::buffer_ostream bufferedOutput(output);
    llvm::legacy::PassManager codegen;
    if (machine->addPassesToEmitFile(codegen, bufferedOutput, nullptr,
                                     llvm::CodeGenFileType::AssemblyFile))
      return fail("AMD target cannot emit AMDGCN assembly", error);
    codegen.run(*module);
  }

  reportTimings(options);
  return publish(assembly, amdgcn, amdgcnSize, "AMDGCN assembly result", error);
}

// Emit the pre-machine-scheduler MIR for `llvmIR`, together with the scheduling
// DAG built on that same MachineFunction.
//
// Both buffers go back to the caller: this library never touches the
// filesystem or reads Triton's environment.
extern "C" TRITON_AMD_EXPORT int triton_amdgpu_translate_to_mir(
    const char *llvmIR, size_t llvmIRSize, const CodegenOptions *options,
    char **mir, size_t *mirSize, char **dag, size_t *dagSize, char **error) {
  if (error)
    *error = nullptr;
  if (mir)
    *mir = nullptr;
  if (mirSize)
    *mirSize = 0;
  if (dag)
    *dag = nullptr;
  if (dagSize)
    *dagSize = 0;

  if (!llvmIR || !options || !mir || !mirSize || !dag || !dagSize)
    return fail("invalid AMD MIR translation arguments", error);
  if (int status = validateOptions(options, error))
    return status;

  std::call_once(targetInitialization, initializeTarget);

  std::vector<ScopedLLVMOptions::Setting> settings =
      collectOptionSettings(options);
  // Stop right after the scheduling-DAG pass, which substitutes itself for the
  // machine scheduler (see LivePipelineDAGEmission). This truncates the
  // pipeline at exactly the same point -stop-before=machine-scheduler did, so
  // the MIR dumped below is unchanged.
  settings.emplace_back("stop-after", llvm::mir_dag::livePipelineDAGPassName());

  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module;
  std::optional<ScopedLLVMOptions> optionScope;
  std::unique_ptr<llvm::TargetMachine> machine;
  if (int status = prepareModule(llvmIR, llvmIRSize, options, settings, context,
                                 module, optionScope, machine, error))
    return status;

  llvm::StripDebugInfo(*module);

  // The DAG pass holds the machine scheduler's slot, so the DAG describes
  // exactly the MachineFunction printed here: (bb, position) maps 1:1 onto the
  // dumped body lines, `bb` being the number in the printer's `bb.N` labels.
  std::string mirText;
  std::string dagText;
  {
    llvm::mir_dag::LivePipelineDAGEmission dagEmission(&dagText);
    llvm::raw_string_ostream output(mirText);
    llvm::buffer_ostream bufferedOutput(output);
    llvm::legacy::PassManager codegen;
    if (machine->addPassesToEmitFile(codegen, bufferedOutput, nullptr,
                                     llvm::CodeGenFileType::AssemblyFile))
      return fail("AMD target cannot emit MIR", error);
    codegen.run(*module);
  }

  reportTimings(options);

  if (int status = publish(mirText, mir, mirSize, "MIR result", error))
    return status;
  if (int status =
          publish(dagText, dag, dagSize, "scheduling DAG result", error)) {
    triton_amdgpu_free(*mir);
    *mir = nullptr;
    *mirSize = 0;
    return status;
  }
  return 0;
}

// Resume code generation from `mirText`, which must be MIR this library
// produced, and emit AMDGCN assembly (or an object file when emitObject is
// set).
extern "C" TRITON_AMD_EXPORT int
triton_amdgpu_translate_mir_to_asm(const char *mirText, size_t mirTextSize,
                                   const CodegenOptions *options, char **output,
                                   size_t *outputSize, char **error) {
  if (error)
    *error = nullptr;
  if (output)
    *output = nullptr;
  if (outputSize)
    *outputSize = 0;

  if (!mirText || !options || !output || !outputSize)
    return fail("invalid AMD MIR code-generation arguments", error);
  if (int status = validateOptions(options, error))
    return status;

  std::call_once(targetInitialization, initializeTarget);

  std::vector<ScopedLLVMOptions::Setting> settings =
      collectOptionSettings(options);
  // machine-scheduler is the anchor other passes are inserted around, so start
  // before it and disable it; starting after it would drop those passes.
  settings.emplace_back("start-before", "machine-scheduler");
  settings.emplace_back("enable-misched",
                        options->enableMISched ? "true" : "false");
  settings.emplace_back("enable-post-misched",
                        options->enableMISched ? "true" : "false");
  ScopedLLVMOptions optionScope(settings);

  llvm::LLVMContext context;
  applyContextOptions(context, settings);
  auto buffer = llvm::MemoryBuffer::getMemBuffer(
      llvm::StringRef(mirText, mirTextSize), "triton-amd-mir", false);
  std::unique_ptr<llvm::MIRParser> mirParser =
      llvm::createMIRParser(std::move(buffer), context);
  if (!mirParser)
    return fail("failed to create MIR parser", error);

  std::unique_ptr<llvm::Module> module = mirParser->parseIRModule();
  if (!module)
    return fail("failed to parse MIR IR module", error);

  std::unique_ptr<llvm::TargetMachine> machine =
      createTargetMachine(*module, options, error);
  if (!machine)
    return 1;

  llvm::legacy::PassManager pass;

  // Loading MIR directly skips the IR passes that would register
  // ScopedNoAliasAA. Without it the machine scheduler cannot prove async buffer
  // loads (BUFFER_LOAD_DWORDX4_LDS) do not alias LDS reads (DS_READ), and the
  // spurious dependencies cost ~30%.
  pass.add(llvm::createScopedNoAliasAAWrapperPass());

  std::string result;
  {
    llvm::raw_string_ostream stream(result);
    llvm::buffer_ostream pstream(stream);

    auto fileType = options->emitObject ? llvm::CodeGenFileType::ObjectFile
                                        : llvm::CodeGenFileType::AssemblyFile;

    // MMI must exist before addPassesToEmitFile so the emitted passes share it,
    // and the machine functions can only be parsed into it afterwards. The
    // pass manager only takes ownership once addPassesToEmitFile succeeds.
    auto MMIWP =
        std::make_unique<llvm::MachineModuleInfoWrapperPass>(machine.get());

    if (machine->addPassesToEmitFile(pass, pstream, nullptr, fileType,
                                     /*NoVerify*/ false, MMIWP.get()))
      return fail("AMD target cannot emit code from MIR", error);
    llvm::MachineModuleInfo &MMI = MMIWP->getMMI();
    MMIWP.release();

    if (mirParser->parseMachineFunctions(*module, MMI))
      return fail("failed to parse machine functions from MIR", error);

    pass.run(*module);
  }

  reportTimings(options);
  return publish(result, output, outputSize, "MIR code-generation result",
                 error);
}

extern "C" TRITON_AMD_EXPORT int
triton_amdgpu_assemble(const char *assembly, size_t assemblySize,
                       const char *triple, const char *processor,
                       const char *features, char **object, size_t *objectSize,
                       char **error) {
  if (error)
    *error = nullptr;
  if (object)
    *object = nullptr;
  if (objectSize)
    *objectSize = 0;

  if (!assembly || !triple || !processor || !features || !object || !objectSize)
    return fail("invalid AMD assembly arguments", error);

  std::call_once(targetInitialization, initializeTarget);

  ScopedLLVMOptions optionScope({});
  llvm::Triple targetTriple(triple);
  std::string targetError;
  const llvm::Target *target =
      llvm::TargetRegistry::lookupTarget(targetTriple, targetError);
  if (!target)
    return fail("target lookup error: " + targetError, error);

  llvm::SourceMgr sourceManager;
  sourceManager.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(assembly, assemblySize),
                                       "triton-amdgpu-assembler", false),
      llvm::SMLoc());

  const llvm::MCTargetOptions options;
  std::unique_ptr<llvm::MCRegisterInfo> registers(
      target->createMCRegInfo(targetTriple));
  std::unique_ptr<llvm::MCAsmInfo> asmInfo(
      target->createMCAsmInfo(*registers, targetTriple, options));
  std::unique_ptr<llvm::MCSubtargetInfo> subtarget(
      target->createMCSubtargetInfo(targetTriple, processor, features));

  llvm::MCContext context(targetTriple, *asmInfo, *registers, *subtarget,
                          &sourceManager);
  std::unique_ptr<llvm::MCObjectFileInfo> objectInfo(
      target->createMCObjectFileInfo(context, /*PIC=*/false,
                                     /*LargeCodeModel=*/false));
  context.setObjectFileInfo(objectInfo.get());

  llvm::SmallString<128> workingDirectory;
  if (!llvm::sys::fs::current_path(workingDirectory))
    context.setCompilationDir(workingDirectory);

  llvm::SmallVector<char, 0> result;
  llvm::raw_svector_ostream output(result);
  std::unique_ptr<llvm::MCInstrInfo> instructions(target->createMCInstrInfo());
  std::unique_ptr<llvm::MCCodeEmitter> emitter(
      target->createMCCodeEmitter(*instructions, context));
  std::unique_ptr<llvm::MCAsmBackend> backend(
      target->createMCAsmBackend(*subtarget, *registers, options));
  std::unique_ptr<llvm::MCObjectWriter> writer(
      backend->createObjectWriter(output));
  std::unique_ptr<llvm::MCStreamer> streamer(target->createMCObjectStreamer(
      targetTriple, context, std::move(backend), std::move(writer),
      std::move(emitter), *subtarget));

  std::unique_ptr<llvm::MCAsmParser> parser(
      createMCAsmParser(sourceManager, context, *streamer, *asmInfo));
  std::unique_ptr<llvm::MCTargetAsmParser> targetParser(
      target->createMCAsmParser(*subtarget, *parser, *instructions));
  if (!targetParser)
    return fail("AMD assembler initialization error", error);

  parser->setTargetParser(*targetParser);
  if (parser->Run(/*NoInitialTextSection=*/false))
    return fail("AMD assembler rejected generated AMDGCN", error);

  return publish(llvm::StringRef(result.data(), result.size()), object,
                 objectSize, "AMD object result", error);
}

// Take the LLVM IR Triton's core library translated from MLIR (bitcode or
// text) through every LLVM step before code generation: data layout,
// device-library linking, the O3 pipeline and the AMD fixups after it. Returns
// the optimized module as text, which is the llir stage.
extern "C" TRITON_AMD_EXPORT int triton_amdgpu_optimize_module(
    const char *llvmIR, size_t llvmIRSize, const CodegenOptions *options,
    const ModuleOptions *moduleOptions, char **optimizedIR,
    size_t *optimizedIRSize, char **error) {
  if (error)
    *error = nullptr;
  if (optimizedIR)
    *optimizedIR = nullptr;
  if (optimizedIRSize)
    *optimizedIRSize = 0;

  if (!llvmIR || !options || !moduleOptions || !optimizedIR ||
      !optimizedIRSize)
    return fail("invalid AMD module optimization arguments", error);
  if (int status = validateOptions(options, error))
    return status;

  std::call_once(targetInitialization, initializeTarget);

  std::vector<ScopedLLVMOptions::Setting> settings =
      collectOptionSettings(options);
  ScopedLLVMOptions optionScope(settings);

  llvm::LLVMContext context;
  applyContextOptions(context, settings);
  llvm::SMDiagnostic diagnostic;
  auto buffer = llvm::MemoryBuffer::getMemBuffer(
      llvm::StringRef(llvmIR, llvmIRSize), "triton-amd-llir", false);
  std::unique_ptr<llvm::Module> module =
      llvm::parseIR(buffer->getMemBufferRef(), diagnostic, context);
  if (!module) {
    std::string message;
    llvm::raw_string_ostream stream(message);
    diagnostic.print("triton-amd-llir", stream);
    return fail(message, error);
  }

  llvm::Function *kernel = findKernel(*module);
  if (!kernel)
    return fail("could not find the kernel function", error);

  std::unique_ptr<llvm::TargetMachine> machine =
      createTargetMachine(*module, options, error);
  if (!machine)
    return 1;

  if (int status =
          linkExternLibraries(*module, moduleOptions->externLibraries, error))
    return status;

  if (moduleOptions->expertSchedulingMode)
    for (llvm::Function &function : module->functions())
      if (!function.isDeclaration())
        function.addFnAttr("amdgpu-expert-scheduling-mode", "true");

  // Pipeline-affecting attributes such as amdgpu-sched-strategy must be
  // present while the optimizer runs.
  setKernelAttributes(*kernel, moduleOptions->kernelAttributes);

  if (!options->disableOptimization) {
    if (options->enableFPFusion)
      enableFPContraction(*module);
    runOptimizationPipeline(*module, *machine, moduleOptions, options->dumpIR);
  }

  // User attributes take precedence over attributes the optimizer inferred.
  setKernelAttributes(*kernel, moduleOptions->kernelAttributes);

  // With architected SGPRs the workgroup IDs live in ttmp7/ttmp9, and Y must
  // be masked unless Z is known unused. The optimizer infers these attributes
  // from workgroup.id calls, but a dispatch dimension can be used without one.
  if (machine->getMCSubtargetInfo().checkFeatures("+architected-sgprs")) {
    kernel->removeFnAttr("amdgpu-no-workgroup-id-x");
    kernel->removeFnAttr("amdgpu-no-workgroup-id-y");
    kernel->removeFnAttr("amdgpu-no-workgroup-id-z");
  }

  if (moduleOptions->anchorLDSBases)
    mlir::triton::AMD::runAnchorLDSBasesPass(*kernel);

  if (moduleOptions->mfmaSchedule)
    mlir::triton::AMD::runMFMASchedulePass(*kernel, options->processor);

  // Device libraries carry Clang version and OpenCL metadata nothing reads.
  if (llvm::NamedMDNode *ident = module->getNamedMetadata("llvm.ident"))
    module->eraseNamedMetadata(ident);
  if (llvm::NamedMDNode *version =
          module->getNamedMetadata("opencl.ocl.version"))
    module->eraseNamedMetadata(version);

  if (moduleOptions->tritonVersion && moduleOptions->tritonVersion[0])
    addVersionInfo(*module, moduleOptions->tritonVersion);

  disablePrintInlining(*module);

  reportTimings(options);

  std::string text;
  {
    llvm::raw_string_ostream stream(text);
    module->print(stream, nullptr);
  }
  return publish(text, optimizedIR, optimizedIRSize, "optimized LLVM IR",
                 error);
}

// Link the relocatable object triton_amdgpu_assemble produced into the final
// code object with this LLVM's LLD. Returns 2 when the library was built
// without LLD, so the caller can fall back to another linker.
extern "C" TRITON_AMD_EXPORT int triton_amdgpu_link(const char *objectPath,
                                                    const char *outputPath,
                                                    char **error) {
  if (error)
    *error = nullptr;
  if (!objectPath || !outputPath)
    return fail("invalid AMD link arguments", error);
#ifndef TRITON_AMD_HAS_LLD
  fail("this AMD code generator was built without LLD", error);
  return 2;
#else
  // LLD resets every LLVM command line option while it parses its arguments,
  // so no compilation that depends on them may be in flight.
  mlir::triton::tools::ExclusiveLLVMOptionAccess exclusiveOptions;
  // --threads=1: LLD's parallelFor uses LLVM's thread pool, which hangs at
  // cleanup in a forked child. --build-id=sha1 lets debuggers and symbol
  // servers find the code object; identical objects get identical IDs.
  std::array arguments{"ld.lld",   "--threads=1", "-shared", "--build-id=sha1",
                       objectPath, "-o",          outputPath};
  std::string message;
  llvm::raw_string_ostream errors(message);
  lld::Result result = lld::lldMain(arguments, llvm::outs(), errors,
                                    {{lld::Gnu, &lld::elf::link}});
  if (result.retCode || !result.canRunAgain) {
    errors.flush();
    return fail(message.empty() ? std::string("LLD failed without a message")
                                : message,
                error);
  }
  return 0;
#endif
}

extern "C" TRITON_AMD_EXPORT void triton_amdgpu_free(void *pointer) {
  std::free(pointer);
}

extern "C" TRITON_AMD_EXPORT const char *triton_amdgpu_revision() {
  return TRITON_AMD_LLVM_REVISION;
}
