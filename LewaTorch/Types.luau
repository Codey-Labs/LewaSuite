--!strict
--!optimize 2
--[[
╔══════════════════════════════════════════════════════════════════════════════╗
║  LewaTorch.Types  ─  Single authoritative type vocabulary (clean-sheet)        ║
║  Version: 6.0.0                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝

RULES
─────
• ONE file for all cross-module contracts.
• Runtime enums are symbols via newproxy.
• Types are contracts, not implementation ownership.
--]]

local Flux = require(script.Parent.Flux)
local Promise = require(script.Parent.Flux.Promise)

-- Fallback if Flux.Promise missing, but we have Flux.Promise path above.
-- Ensure Promise fallback:
local _Promise = Promise

local Types = {}

--////////////////////////////////////////////////////////////////////
-- SYMBOL / ENUM SYSTEM
--////////////////////////////////////////////////////////////////////

local function Symbol(label: string): {}
	local s = newproxy(true)
	getmetatable(s :: {}).__tostring = function(): string
		return "LewaTorch." .. label
	end
	return s :: {}
end

Types.Symbol = Symbol

-- Task 174fo: LewaTorch.All marks a full dimension or a default slice bound.
local AllSymbol = Symbol("All")
Types.All = AllSymbol

--////////////////////////////////////////////////////////////////////
-- ENUMS
--////////////////////////////////////////////////////////////////////

local DeviceEnum = {
	CPU = Symbol("Device.CPU"),
	Auto = Symbol("Device.Auto"),
	CUDA = Symbol("Device.CUDA"),
	-- 174ax: callers asked for a GPU by name. It is a real device value now, and set_config refuses moving
	-- a tensor to it (the storage never leaves the device it was allocated on) instead of a nil lookup
	-- that silently did nothing.
	GPU = Symbol("Device.GPU"),
}

local DTypeEnum = {
	Float16 = Symbol("DType.Float16"),
	Float32 = Symbol("DType.Float32"),
	Float64 = Symbol("DType.Float64"),
	BFloat16 = Symbol("DType.BFloat16"),
	Int8 = Symbol("DType.Int8"),
	Int16 = Symbol("DType.Int16"),
	Int32 = Symbol("DType.Int32"),
	Int64 = Symbol("DType.Int64"),
	Int128 = Symbol("DType.Int128"),
	UInt8 = Symbol("DType.UInt8"),
	UInt16 = Symbol("DType.UInt16"),
	UInt32 = Symbol("DType.UInt32"),
	UInt64 = Symbol("DType.UInt64"),
	UInt128 = Symbol("DType.UInt128"),
	Bool = Symbol("DType.Bool"),
}

local RepresentationEnum = {
	Native = Symbol("Representation.Native"),
	Software = Symbol("Representation.Software"),
	Packed = Symbol("Representation.Packed"),
}

local ReduceEnum = {
	Sum = Symbol("Reduce.Sum"),
	Mean = Symbol("Reduce.Mean"),
	Max = Symbol("Reduce.Max"),
	Min = Symbol("Reduce.Min"),
	Prod = Symbol("Reduce.Prod"),
}

local PadModeEnum = {
	Zeros = Symbol("PadMode.Zeros"),
	Reflect = Symbol("PadMode.Reflect"),
	Replicate = Symbol("PadMode.Replicate"),
}

local LayoutEnum = {
	Contiguous = Symbol("Layout.Contiguous"),
	Strided = Symbol("Layout.Strided"),
}

local TrainingModeEnum = {
	Train = Symbol("TrainingMode.Train"),
	Eval = Symbol("TrainingMode.Eval"),
}

local AutogradModeEnum = {
	Enabled = Symbol("Autograd.Enabled"),
	Disabled = Symbol("Autograd.Disabled"),
	Inference = Symbol("Autograd.Inference"),
}

local ReductionModeEnum = {
	KeepDim = Symbol("ReductionMode.KeepDim"),
	Squeeze = Symbol("ReductionMode.Squeeze"),
}

local InitEnum = {
	Zeros = Symbol("Init.Zeros"),
	Ones = Symbol("Init.Ones"),
	Uniform = Symbol("Init.Uniform"),
	Normal = Symbol("Init.Normal"),
	XavierUniform = Symbol("Init.XavierUniform"),
	XavierNormal = Symbol("Init.XavierNormal"),
	HeUniform = Symbol("Init.HeUniform"),
	HeNormal = Symbol("Init.HeNormal"),
	Orthogonal = Symbol("Init.Orthogonal"),
}

local InterpolationEnum = {
	Nearest = Symbol("Interpolation.Nearest"),
	Linear = Symbol("Interpolation.Linear"),
	Bilinear = Symbol("Interpolation.Bilinear"),
	Bicubic = Symbol("Interpolation.Bicubic"),
}

local PaddingEnum = {
	Valid = Symbol("Padding.Valid"),
	Same = Symbol("Padding.Same"),
}

local ActivationEnum = {
	ReLU = Symbol("Activation.ReLU"),
	GELU = Symbol("Activation.GELU"),
	Sigmoid = Symbol("Activation.Sigmoid"),
	Tanh = Symbol("Activation.Tanh"),
	Softmax = Symbol("Activation.Softmax"),
	LogSoftmax = Symbol("Activation.LogSoftmax"),
	SiLU = Symbol("Activation.SiLU"),
}

local OptimizerEnum = {
	SGD = Symbol("Optimizer.SGD"),
	Adam = Symbol("Optimizer.Adam"),
	AdamW = Symbol("Optimizer.AdamW"),
}

local ReductionAlgorithmEnum = {
	Auto = Symbol("ReductionAlgorithm.Auto"),
	Naive = Symbol("ReductionAlgorithm.Naive"),
	Pairwise = Symbol("ReductionAlgorithm.Pairwise"),
	Kahan = Symbol("ReductionAlgorithm.Kahan"),
}

local RoundModeEnum = {
	HalfToEven = Symbol("RoundMode.HalfToEven"),
	HalfToOdd = Symbol("RoundMode.HalfToOdd"),
	HalfUp = Symbol("RoundMode.HalfUp"),
	HalfDown = Symbol("RoundMode.HalfDown"),
	HalfAwayFromZero = Symbol("RoundMode.HalfAwayFromZero"),
	HalfTowardZero = Symbol("RoundMode.HalfTowardZero"),
}

-- Task 104: stable string keys for round modes in ExecutionContext, so
-- Params.Extract can carry them through Graph capture and Actor dispatch.
local RoundModeNames = table.freeze({
	[RoundModeEnum.HalfToEven] = "half_to_even",
	[RoundModeEnum.HalfToOdd] = "half_to_odd",
	[RoundModeEnum.HalfUp] = "half_up",
	[RoundModeEnum.HalfDown] = "half_down",
	[RoundModeEnum.HalfAwayFromZero] = "half_away_from_zero",
	[RoundModeEnum.HalfTowardZero] = "half_toward_zero",
})

local ExecutionModeEnum = {
	Eager = Symbol("ExecutionMode.Eager"),
	Capture = Symbol("ExecutionMode.Capture"),
	Compiled = Symbol("ExecutionMode.Compiled"),
}

local KernelKindEnum = {
	Generic = Symbol("KernelKind.Generic"),
	Specialized = Symbol("KernelKind.Specialized"),
	Fused = Symbol("KernelKind.Fused"),
}

local CacheModeEnum = {
	Disabled = Symbol("CacheMode.Disabled"),
	Auto = Symbol("CacheMode.Auto"),
	Force = Symbol("CacheMode.Force"),
}

local MemoryFormatEnum = {
	Contiguous = Symbol("MemoryFormat.Contiguous"),
	Strided = Symbol("MemoryFormat.Strided"),
	Preserve = Symbol("MemoryFormat.Preserve"),
}

local OutputModeEnum = {
	Allocate = Symbol("OutputMode.Allocate"),
	Explicit = Symbol("OutputMode.Explicit"),
	InplaceSelf = Symbol("OutputMode.InplaceSelf"),
	Reuse = Symbol("OutputMode.Reuse"),
}

-- Freeze for immutability
table.freeze(DeviceEnum)
table.freeze(DTypeEnum)
table.freeze(RepresentationEnum)
table.freeze(ReduceEnum)
table.freeze(PadModeEnum)
table.freeze(LayoutEnum)
table.freeze(TrainingModeEnum)
table.freeze(AutogradModeEnum)
table.freeze(ReductionModeEnum)
table.freeze(InitEnum)
table.freeze(InterpolationEnum)
table.freeze(PaddingEnum)
table.freeze(ActivationEnum)
table.freeze(OptimizerEnum)
table.freeze(ReductionAlgorithmEnum)
table.freeze(RoundModeEnum)
table.freeze(ExecutionModeEnum)
table.freeze(KernelKindEnum)
table.freeze(CacheModeEnum)
table.freeze(MemoryFormatEnum)
table.freeze(OutputModeEnum)

local Enums = table.freeze({
	Device = DeviceEnum,
	DType = DTypeEnum,
	Representation = RepresentationEnum,
	Reduce = ReduceEnum,
	PadMode = PadModeEnum,
	Layout = LayoutEnum,
	TrainingMode = TrainingModeEnum,
	AutogradMode = AutogradModeEnum,
	ReductionMode = ReductionModeEnum,
	Init = InitEnum,
	Interpolation = InterpolationEnum,
	Padding = PaddingEnum,
	Activation = ActivationEnum,
	Optimizer = OptimizerEnum,
	ReductionAlgorithm = ReductionAlgorithmEnum,
	RoundMode = RoundModeEnum,
	ExecutionMode = ExecutionModeEnum,
	KernelKind = KernelKindEnum,
	CacheMode = CacheModeEnum,
	MemoryFormat = MemoryFormatEnum,
	OutputMode = OutputModeEnum,
})

Types.Enums = Enums
Types.RoundModeNames = RoundModeNames
Types.DeviceEnum = DeviceEnum
Types.DTypeEnum = DTypeEnum
Types.RepresentationEnum = RepresentationEnum

--////////////////////////////////////////////////////////////////////
-- ENUM TYPES
--////////////////////////////////////////////////////////////////////

export type Device = typeof(DeviceEnum.CPU)
export type DType = typeof(DTypeEnum.Float32)
export type Representation = typeof(RepresentationEnum.Native)
export type Reduce = typeof(ReduceEnum.Sum)
export type PadMode = typeof(PadModeEnum.Zeros)
export type Layout = typeof(LayoutEnum.Contiguous)
export type TrainingMode = typeof(TrainingModeEnum.Train)
export type AutogradMode = typeof(AutogradModeEnum.Enabled)
export type ReductionMode = typeof(ReductionModeEnum.KeepDim)
export type Init = typeof(InitEnum.Zeros)
export type Interpolation = typeof(InterpolationEnum.Nearest)
export type Padding = typeof(PaddingEnum.Valid)
export type Activation = typeof(ActivationEnum.ReLU)
export type Optimizer = typeof(OptimizerEnum.SGD)
export type ReductionAlgorithm = typeof(ReductionAlgorithmEnum.Auto)
export type RoundMode = typeof(RoundModeEnum.HalfToEven)
export type ExecutionMode = typeof(ExecutionModeEnum.Eager)
export type KernelKind = typeof(KernelKindEnum.Generic)
export type CacheMode = typeof(CacheModeEnum.Auto)
export type MemoryFormat = typeof(MemoryFormatEnum.Contiguous)
export type OutputMode = typeof(OutputModeEnum.Allocate)
export type Enums = typeof(Enums)

--////////////////////////////////////////////////////////////////////
-- PRIMITIVE SHARED TYPES
--////////////////////////////////////////////////////////////////////

export type Shape = {number}
export type Strides = {number}
export type Indices = {number}
export type SliceAll = typeof(AllSymbol)
export type SliceBound = number | SliceAll
-- A slice key is a table of per-dimension entries passed to t[{...}]. SliceSpec is the
-- public helper alias for the same union, so `local p: Types.SliceSpec = {1, 5}` can be
-- passed straight to `v[p]`. Luau 0.751 checks table literals in an index expression
-- without contextual typing and arrays are invariant, so this union spells out the
-- element-type combinations that the documented forms infer (number, optional number,
-- All, nested slice tables). Wrong element types such as {true} or {1, "x"} are rejected
-- at compile time. String-only tables such as {foo = 1} and tables with more than 3
-- entries are still accepted by Luau's structural table types and are rejected by the
-- runtime with named slice errors (task 174fr).
export type SliceKey =
	{number}
	| {number?}
	| {SliceAll}
	| {SliceBound}
	| {SliceBound?}
	| {{number}}
	| {{number?}}
	| {{SliceAll}}
	| {{SliceBound}}
	| {number | {number}}
	| {number | SliceBound}
	| {number | {SliceBound}}
	| {SliceAll | {number}}
	| {SliceAll | SliceBound | {number}}
	| {SliceAll | SliceBound | {SliceBound}}
export type SliceSpec = SliceKey
export type UnaryOp = (value: number) -> number
export type BinaryOp = (a: number, b: number) -> number
export type VariadicOp = (values: {number}) -> number
export type PromiseType = typeof(_Promise.new(function() end))
export type Signal<T...> = Flux.Signal<T...>

-- Number-level custom kernels (LewaTorch.RegisterKernel).
export type KernelParam = number | boolean | string | {number}
export type KernelParams = {[string]: KernelParam}
export type KernelNumberTable = {[number]: number}

-- Wide integer representations (structural, not Luau number)
export type UInt64Value = { lo: number, hi: number }
export type Int64Value = { lo: number, hi: number }
export type UInt128Value = { w0: number, w1: number, w2: number, w3: number }
export type Int128Value = { w0: number, w1: number, w2: number, w3: number }
export type ScalarWord = number | UInt64Value | Int64Value | UInt128Value | Int128Value
-- Float16/BFloat16 encoded as u16 bits
export type Float16Bits = number
export type BFloat16Bits = number

--////////////////////////////////////////////////////////////////////
-- DTYPE DESCRIPTOR
--////////////////////////////////////////////////////////////////////

export type DTypeDescriptor = {
	name: DType,
	byteSize: number,
	representation: Representation,
	isFloatingPoint: boolean,
	isInteger: boolean,
	isSigned: boolean,
	isBoolean: boolean,
	supportsGrad: boolean,
	label: string,
}

export type DTypeInfo = DTypeDescriptor

export type DTypeConfig = {
	dtype: DType,
	cast: boolean?,
}

--////////////////////////////////////////////////////////////////////
-- STORAGE
--////////////////////////////////////////////////////////////////////

export type StorageChunk = {
	index: number,
	buffer: buffer,
	byteSize: number,
}

export type StorageSpan = {
	chunkIndex: number,
	buffer: buffer,
	offset: number,
	length: number,
}

export type StorageAllocation = {
	totalBytes: number,
	chunkSize: number,
	chunkCount: number,
}

export type StorageStatistics = {
	totalBytes: number,
	chunkCount: number,
	chunkSize: number,
}

export type Storage = {
	GetByteSize: (self: Storage) -> number,
	GetChunkSize: (self: Storage) -> number,
	GetChunkCount: (self: Storage) -> number,
	GetChunk: (self: Storage, index: number) -> StorageChunk,
	GetSpans: (self: Storage, byteOffset: number, byteLength: number) -> {StorageSpan},
	-- Task 105: optional single-range resolve (buffer, offset) without a span table; nil on cross-chunk.
	GetSpanAt: ((self: Storage, byteOffset: number, byteLength: number) -> (buffer?, number?))?,
	GetStatistics: (self: Storage) -> StorageStatistics,
}

export type StorageHandle = {
	storage: Storage,
	_hver: number?,
	Retain: (self: StorageHandle) -> (),
	Release: (self: StorageHandle) -> (),
	GetRefCount: (self: StorageHandle) -> number,
}

--////////////////////////////////////////////////////////////////////
-- CONFIG
--////////////////////////////////////////////////////////////////////

export type ParallelConfig = {
	Workers: number?,
}

export type BackwardOptions = {
    grad: Tensor?,
    cachePath: boolean?,
    retain_graph: boolean?,
    retainGraph: boolean?,
    create_graph: boolean?,
    createGraph: boolean?,
}

export type IOEntry = {name: string, tensor: Tensor}
export type IOValue = string | number | boolean | {number} | {string} | {boolean}
export type IOImport = {entries: {IOEntry}, metadata: {[string]: IOValue}}

export type TensorConfig = {
	dtype: DType?,
	device: Device?,
	requires_grad: boolean?,
	retain_grad: boolean?,
	Parallel: ParallelConfig?,
	ChunkSize: number?,
	cast: boolean?,
	operationYieldCount: number?,
}

export type GlobalConfig = {
    anomaly: boolean?,
	Parallel: ParallelConfig?,
	DefaultDType: DType?,
	DefaultDevice: Device?,
	DefaultChunkSize: number?,
	operationYieldCount: number?,
}

--////////////////////////////////////////////////////////////////////
-- TENSOR PRIVATE (internal, but typed here for weak map)
--////////////////////////////////////////////////////////////////////

export type TensorPrivate = {
	_storageHandle: StorageHandle,
	_releaseOnGraphFree: boolean?,
	shape: Shape,
	strides: Strides,
	numel: number,
	ndim: number,
	offset: number,
	dtype: DType,
	device: Device,
	layout: Layout,
	memoryFormat: MemoryFormat,
	requires_grad: boolean,
	grad: Tensor?,
	_retain_grad: boolean,
	_gradCache: GradCacheEntry?,
	_cacheVersion: number,
	_op: string?,
	_graphFreed: boolean?,
	_children: {Tensor}?,
	_backward: ((Tensor, Tensor) -> {Tensor?})?,
	_saved: SavedValues?,
	_version: number,
	_compiled: boolean,
	_constant: number?,
	_destroyed: boolean,
	_configOverride: TensorConfig?,
	_sigGradReady: Signal<Tensor>?,
	_sigDataChange: Signal<Tensor>?,
	_sigShapeChange: Signal<Tensor>?,
	_sigDestroy: Signal<Tensor>?,
	_sigBackwardComplete: Signal<Tensor>?,
	_sigOpRecorded: OpRecordedSignal?,
	_sigAsyncComplete: AsyncCompleteSignal?,
	data: buffer?,
}

--////////////////////////////////////////////////////////////////////
-- AUTOGRAD
--////////////////////////////////////////////////////////////////////

export type Gradient = Tensor
export type GradCacheEntry = { grad: Tensor, version: number }
export type SavedTensor = { tensor: Tensor, version: number }
export type SavedValue = Tensor | number | boolean | Shape | Strides
export type SavedValues = { [string]: SavedValue }
export type AutogradEdge = { parent: Tensor, node: AutogradNode }
export type AutogradNode = {
	id: number,
	op: string,
	parents: {Tensor},
	output: Tensor?,
	backward: (self: AutogradNode, gradient: Tensor) -> {Tensor?},
	saved: {SavedTensor}?,
}
export type AutogradGraph = { nodes: {AutogradNode} }
export type AutogradContext = { mode: AutogradMode, training: TrainingMode }
export type BackwardContext = { cachePath: boolean, createGraph: boolean, retainGraph: boolean }
export type PathCacheEntry = {
	key: string,
	version: number,
	savedVersions: { [Tensor]: number },
	chain: {Tensor}, -- reusable backward chain
}

--////////////////////////////////////////////////////////////////////
-- EXECUTION
--////////////////////////////////////////////////////////////////////

export type ExecutionContext = {
	mode: ExecutionMode,
	training: TrainingMode,
	autograd: AutogradMode,
	device: Device?,
	dtype: DType?,
	Parallel: ParallelConfig?,
	cacheMode: CacheMode?,
	cachePath: boolean?,
	dim: number?,
	keepdim: boolean?,
	params: KernelParams?,
	-- Op-specific options carried by kernels through ctx.execution.
	stride: {number}?,
	padding: {number}?,
	dilation: {number}?,
	outputPadding: {number}?,
	outputSize: number | {number}?,
	kernel: {number}?,
	groups: number?,
	value: number | boolean | {number}?,
	minV: number?,
	maxV: number?,
	roundNd: number?,
	roundMode: string?,
	alpha: number?,
	beta: number?,
	offset: number?,
	k: number?,
	p: number?,
	blank: number?,
	rtol: number?,
	atol: number?,
	count_include_pad: boolean?,
}

export type OperationInput = Tensor | number | boolean
export type OperationInputs = {OperationInput}
export type DataBatch = {
    inputs: Tensor,
    targets: Tensor?,
}

export type RuntimeValue = number | boolean | string | Tensor | {RuntimeValue} | {[string]: RuntimeValue}
-- Typed payload for closure-carrying graph nodes (map/map2/sum_expr replay adapters).
export type ClosureCallback = (...Tensor) -> RuntimeValue
export type ClosurePayload = {
    kind: string,
    fn: ClosureCallback,
    dfn: ClosureCallback?,
    dim: DimArg?,
}
export type ClosureMap = { [number]: ClosurePayload }
export type CaptureBuilder = {
    AddInput: (self: CaptureBuilder, name: string, shape: Shape?, dtype: DType?) -> number,
    AddNode: (self: CaptureBuilder, op: Operation, inputs: {number}, shape: Shape?, dtype: DType?, params: {[string]: number | boolean | string | {number}}?) -> number,
    AddConstant: (self: CaptureBuilder, t: Tensor) -> number,
    StashClosure: (self: CaptureBuilder, id: number, payload: ClosurePayload) -> (),
}

export type Dataset = {
    len: (self: Dataset) -> number,
    batchRows: (self: Dataset, positions: {number}) -> DataBatch,
}

export type BatchSampler = {
    len: (self: BatchSampler) -> number,
    iter: (self: BatchSampler) -> () -> {number}?,
}

export type DataLoaderOptions = {
    shuffle: boolean?,
    drop_last: boolean?,
    seed: number?,
    collate_fn: ((DataBatch) -> DataBatch)?,
    batch_sampler: BatchSampler?,
    num_workers: number?,
    pin_memory: boolean?,
}
export type OperationOutput = Tensor
export type OperationDefinition = {
	name: string,
	differentiable: boolean,
	fusible: boolean,
	validate: (inputs: OperationInputs, context: ExecutionContext) -> (),
	inferShape: (inputs: OperationInputs, ctx: ExecutionContext?) -> Shape,
	inferShapes: ((inputs: OperationInputs, ctx: ExecutionContext?) -> {Shape})?,
	inferDType: (inputs: OperationInputs, ctx: ExecutionContext?) -> DType,
	inferDevice: (inputs: OperationInputs, ctx: ExecutionContext?) -> Device,
}
export type Operation = { name: string, differentiable: boolean, fusible: boolean }
export type OperationContext = { execution: ExecutionContext, autograd: AutogradContext }
export type ExecutionRequest = { operation: Operation, inputs: OperationInputs, context: ExecutionContext }

--////////////////////////////////////////////////////////////////////
-- KERNELS
--////////////////////////////////////////////////////////////////////

export type KernelSignature = {
	operation: string,
	dtype: DType?,
	device: Device?,
	inputCount: number,
	outputCount: number,
	kind: KernelKind,
}
export type KernelContext = {
	execution: ExecutionContext,
	inputs: {Tensor},
	outputs: {Tensor},
	workRange: {number}?, -- [start, end) linear range
	shape: Shape?,
	strides: {Strides}?,
	dtype: DType?,
}
export type Kernel = {
	name: string,
	kind: KernelKind,
	signature: KernelSignature,
	canExecute: (self: Kernel, context: KernelContext) -> boolean,
	execute: (self: Kernel, context: KernelContext) -> (),
}

--////////////////////////////////////////////////////////////////////
-- PARALLEL (actor task messages are plain data: no tensors, functions,
-- or userdata cross Actor boundaries; dtypes travel as names)
--////////////////////////////////////////////////////////////////////

export type TensorPayload = {
	shape: Shape,
	strides: Strides,
	dtypeName: string,
	bytes: string,
}
export type ActorTask = {
    id: number,
    kernel: string?,
    kind: string?,
    outShape: Shape?,
    outDtypeName: string?,
    inputs: {TensorPayload}?,
    workRange: {number}?,
    params: {[string]: number | boolean | string | {number}}?,
    aPayload: TensorPayload?,
    bPayload: TensorPayload?,
    sPayload: TensorPayload?,
    bRef: { key: string, uuid: number?, hver: number? }?,
}
export type ActorResult = { ok: boolean, payload: string }
export type ActorHandle = { id: number, actor: Actor, outbox: BindableEvent }
export type ParallelTask = {
	id: number,
	kernel: string,
	outShape: Shape,
	outDtypeName: string,
	inputs: {TensorPayload},
	workRange: {number},
	params: {[string]: number | boolean | string | {number}},
}

--////////////////////////////////////////////////////////////////////
-- SPARSE / QUANTIZED
--////////////////////////////////////////////////////////////////////

export type SparseTensor = {
	indices: Tensor,
	values: Tensor,
	shape: Shape,
	nnz: number,
}
export type QuantTensor = {
	tensor: Tensor,
	scale: number,
	zeroPoint: number,
	shape: Shape,
}

--////////////////////////////////////////////////////////////////////
-- BROADCAST (central)
--////////////////////////////////////////////////////////////////////

export type BroadcastPlan = {
	outShape: Shape,
	aStrides: Strides,
	bStrides: Strides,
	needsBroadcast: boolean,
}

export type InplacePlan = {
	mode: OutputMode,
	canInplace: boolean,
	reason: string?,
	aliasOk: boolean,
}

export type InplaceCapability = {
	supportsInplace: boolean,
	minBytes: number?,
	requiresContiguous: boolean?,
}

--////////////////////////////////////////////////////////////////////
-- GRAPH / IR
--////////////////////////////////////////////////////////////////////

export type GraphNodeId = number
export type GraphInput = { id: GraphNodeId, name: string?, shape: Shape?, dtype: DType? }
export type GraphOutput = { id: GraphNodeId }
export type GraphNode = {
	id: GraphNodeId,
	operation: Operation,
	inputs: {GraphNodeId},
	outputs: {GraphNodeId},
	params: {[string]: number | boolean | string | {number}}?,
}
export type Graph = { inputs: {GraphInput}, nodes: {GraphNode}, outputs: {GraphOutput} }
export type GraphValue = { id: GraphNodeId, shape: Shape?, strides: Strides?, dtype: DType?, data: {number}?, constant: boolean?, tensor: Tensor? }
export type GraphIR = { graph: Graph, values: {[GraphNodeId]: GraphValue} }

--////////////////////////////////////////////////////////////////////
-- NESTED TABLES (Tensor.to_nested_table)
--////////////////////////////////////////////////////////////////////

export type NestedTable = {number | NestedTable}

--////////////////////////////////////////////////////////////////////
-- OPTIMIZATION / FUSION / PLAN
--////////////////////////////////////////////////////////////////////

export type OptimizationPass = { name: string, run: (self: OptimizationPass, graph: GraphIR) -> GraphIR }
export type OptimizationConfig = {
	enableConstantFolding: boolean?,
	enableDeadNodeElimination: boolean?,
	enableCommonSubexpressionElimination: boolean?,
	enableShapePropagation: boolean?,
	enableDTypePropagation: boolean?,
	enableLayoutOptimization: boolean?,
	enableFusion: boolean?,
	enableSpecialization: boolean?,
	enableKernelSelection: boolean?,
}
export type FusionGroup = { id: number, nodes: {GraphNodeId} }
export type FusionPlan = { groups: {FusionGroup} }
export type ExecutionStep = { kernel: Kernel?, nodes: {GraphNodeId}, kind: KernelKind }
export type MemoryAllocation = { id: number, bytes: number, firstUse: number, lastUse: number }
export type MemoryPlan = { allocations: {MemoryAllocation}, peakBytes: number }
export type ExecutionPlan = {
	steps: {ExecutionStep},
	memory: MemoryPlan,
	inputs: {GraphInput},
	outputs: {GraphOutput},
	device: Device?,
	dtype: DType?,
}
export type CompiledKernelStats = {
	compileTime: number,
	executionTime: number?,
	kernelCount: number,
	nodeCount: number,
	temporaryTensorCount: number,
	allocationCount: number,
	peakMemoryBytes: number,
}
export type KernelExecutionResult = { outputs: {Tensor}, stats: CompiledKernelStats? }
export type CompiledKernel = {
	execute: (self: CompiledKernel, ...Tensor) -> Tensor,
	inspect: (self: CompiledKernel) -> string,
	benchmark: (self: CompiledKernel, iterations: number?) -> CompiledKernelStats,
	profile: (self: CompiledKernel) -> CompiledKernelStats,
	graph: (self: CompiledKernel) -> Graph,
	getPlan: (self: CompiledKernel) -> ExecutionPlan,
}
export type CompiledGraph = typeof(setmetatable({} :: {
	execute: (self: CompiledGraph, ...Tensor) -> Tensor,
	cacheSize: (self: CompiledGraph) -> number,
	clear: (self: CompiledGraph) -> (),
}, {} :: {
	__call: (self: CompiledGraph, ...Tensor) -> Tensor,
}))

--////////////////////////////////////////////////////////////////////
-- PARALLEL
--////////////////////////////////////////////////////////////////////

export type TaskDescriptor = {
	id: number,
	kernelId: string,
	inputs: {Tensor},
	outputs: {Tensor},
	workRange: {number},
	shape: Shape,
	strides: {Strides},
	dtype: DType,
	device: Device,
	params: {[string]: number | string | boolean}?,
}
export type Partition = { start: number, endPos: number }
export type WorkerStats = { id: number, tasksExecuted: number, isIdle: boolean }

--////////////////////////////////////////////////////////////////////
-- SIGNALS
--////////////////////////////////////////////////////////////////////

export type OpRecordedSignal = Signal<string, {Tensor}, Tensor>
export type AsyncCompleteSignal = Signal<string, string>

--////////////////////////////////////////////////////////////////////
-- UTILS (public helper surfaces)
--////////////////////////////////////////////////////////////////////

export type SuggestWorkersOptions = {
	maxWorkers: number?,
	minElementsPerWorker: number?,
}
export type BenchmarkStats = {
	iters: number,
	warmup: number,
	total: number,
	mean: number,
	min: number,
	max: number,
}
export type BenchmarkComparison = {
	a: BenchmarkStats,
	b: BenchmarkStats,
	speedup: number,
	faster: string,
}

--////////////////////////////////////////////////////////////////////
-- TENSOR TYPE (public surface)
--////////////////////////////////////////////////////////////////////

export type Tensor = typeof(setmetatable(
	{} :: {
		[number | SliceKey]: Tensor,
		shape: Shape,
		strides: Strides,
		numel: number,
		ndim: number,
		offset: number,
		dtype: DType,
		device: Device,
		layout: Layout,
		memoryFormat: MemoryFormat,
		requires_grad: boolean,
		grad: Tensor?,
		_storageHandle: StorageHandle,
	_releaseOnGraphFree: boolean?,
		_customOutputIndex: number?,
		_version: number,
		_destroyed: boolean,
		_retain_grad: boolean,
		OnGradReady: Signal<Tensor>,
		OnDataChange: Signal<Tensor>,
		OnShapeChange: Signal<Tensor>,
		OnDestroy: Signal<Tensor>,
		OnBackwardComplete: Signal<Tensor>,
		OnOpRecorded: OpRecordedSignal,
		OnAsyncComplete: AsyncCompleteSignal,
		destroy: (self: Tensor) -> (),
		clone: (self: Tensor) -> Tensor,
		detach: (self: Tensor) -> Tensor,
		get: (self: Tensor, indices: Indices) -> number | UInt64Value | Int64Value | UInt128Value | Int128Value,
		set_: (self: Tensor, indices: Indices, value: number | UInt64Value | Int64Value | UInt128Value | Int128Value) -> (),
		set_flat_: (self: Tensor, index: number, value: number | UInt64Value | Int64Value | UInt128Value | Int128Value) -> (),
		item: (self: Tensor) -> number | UInt64Value | Int64Value | UInt128Value | Int128Value,
		fill_: (self: Tensor, value: number | UInt64Value | Int64Value | UInt128Value | Int128Value) -> Tensor,
		zero_: (self: Tensor) -> Tensor,
		copy_: (self: Tensor, source: Tensor) -> Tensor,
		contiguous: (self: Tensor) -> Tensor,
		is_contiguous: (self: Tensor) -> boolean,
		size: (self: Tensor, dim: number?) -> number,
		is_same_shape: (self: Tensor, other: Tensor) -> boolean,
		reshape: (self: Tensor, shape: Shape) -> Tensor,
		view: (self: Tensor, shape: Shape) -> Tensor,
		flatten: (self: Tensor, startDim: number?, endDim: number?) -> Tensor,
		transpose: (self: Tensor, dim0: number, dim1: number) -> Tensor,
		permute: (self: Tensor, order: Indices) -> Tensor,
		squeeze: (self: Tensor, dim: number?) -> Tensor,
		unsqueeze: (self: Tensor, dim: number) -> Tensor,
		expand: (self: Tensor, shape: Shape) -> Tensor,
		repeat_tensor: (self: Tensor, repeats: Indices) -> Tensor,
		narrow: (self: Tensor, dim: number, start: number, length: number) -> Tensor,
		select: (self: Tensor, dim: number, index: number) -> Tensor,
		chunk: (self: Tensor, chunks: number, dim: number) -> {Tensor},
		split: (self: Tensor, size: number, dim: number) -> {Tensor},
		cat: (self: Tensor, others: {Tensor}, dim: number) -> Tensor,
		stack: (self: Tensor, others: {Tensor}, dim: number) -> Tensor,
		t: (self: Tensor) -> Tensor,
		add: (self: Tensor, other: Tensor | number) -> Tensor,
		sub: (self: Tensor, other: Tensor | number) -> Tensor,
		mul: (self: Tensor, other: Tensor | number) -> Tensor,
		div: (self: Tensor, other: Tensor | number) -> Tensor,
		pow: (self: Tensor, exponent: number) -> Tensor,
		neg: (self: Tensor) -> Tensor,
		abs: (self: Tensor) -> Tensor,
		sqrt: (self: Tensor) -> Tensor,
		exp: (self: Tensor) -> Tensor,
		log: (self: Tensor, base: number | Tensor?) -> Tensor,
		log2: (self: Tensor) -> Tensor,
		log10: (self: Tensor) -> Tensor,
		log1p: (self: Tensor) -> Tensor,
		sin: (self: Tensor) -> Tensor,
		cos: (self: Tensor) -> Tensor,
		tan: (self: Tensor) -> Tensor,
		sign: (self: Tensor) -> Tensor,
		floor: (self: Tensor) -> Tensor,
		ceil: (self: Tensor) -> Tensor,
		round: (self: Tensor, ndigits: number?, mode: RoundMode?) -> Tensor,
		frac: (self: Tensor) -> Tensor,
		reciprocal: (self: Tensor) -> Tensor,
		square: (self: Tensor) -> Tensor,
		clamp: (self: Tensor, min: number, max: number) -> Tensor,
		maximum: (self: Tensor, other: Tensor | number) -> Tensor,
		minimum: (self: Tensor, other: Tensor | number) -> Tensor,
		add_: (self: Tensor, other: Tensor | number) -> Tensor,
		sub_: (self: Tensor, other: Tensor | number) -> Tensor,
		mul_: (self: Tensor, other: Tensor | number) -> Tensor,
		div_: (self: Tensor, other: Tensor | number) -> Tensor,
		log_: (self: Tensor, base: number | Tensor?) -> Tensor,
		log2_: (self: Tensor) -> Tensor,
		log10_: (self: Tensor) -> Tensor,
		log1p_: (self: Tensor) -> Tensor,
		in_place: (self: Tensor, fn: (Tensor) -> ()) -> Tensor,
		matmul: (self: Tensor, other: Tensor) -> Tensor,
		dot: (self: Tensor, other: Tensor) -> Tensor,
		mv: (self: Tensor, vec: Tensor) -> Tensor,
		outer: (self: Tensor, other: Tensor) -> Tensor,
		bmm: (self: Tensor, other: Tensor) -> Tensor,
		addmm: (self: Tensor, mat1: Tensor, mat2: Tensor, alpha: number?, beta: number?) -> Tensor,
		hadamard: (self: Tensor, other: Tensor) -> Tensor,
		kron: (self: Tensor, other: Tensor) -> Tensor,
		diag: (self: Tensor, offset: number?) -> Tensor,
		triu: (self: Tensor, k: number?) -> Tensor,
		tril: (self: Tensor, k: number?) -> Tensor,
		frobenius: (self: Tensor) -> Tensor,
		cross: (self: Tensor, other: Tensor, dim: number?) -> Tensor,
		sum: (self: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
		mean: (self: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
		max: (self: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
		min: (self: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
		prod: (self: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
		var: (self: Tensor, dim: number?, keepdim: boolean?, unbiased: boolean?) -> Tensor,
		std: (self: Tensor, dim: number?, keepdim: boolean?, unbiased: boolean?) -> Tensor,
		norm: (self: Tensor, p: number?, dim: number?, keepdim: boolean?) -> Tensor,
		cumsum: (self: Tensor, dim: number) -> Tensor,
		argmax: (self: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
		argmin: (self: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
		trace: (self: Tensor) -> Tensor,
		sum_expr: (self: Tensor, dim: Indices?, fn: (ctx: SumContext) -> number) -> Tensor,
		eq: (self: Tensor, other: Tensor | number) -> Tensor,
		ne: (self: Tensor, other: Tensor | number) -> Tensor,
		lt: (self: Tensor, other: Tensor | number) -> Tensor,
		le: (self: Tensor, other: Tensor | number) -> Tensor,
		gt: (self: Tensor, other: Tensor | number) -> Tensor,
		ge: (self: Tensor, other: Tensor | number) -> Tensor,
		all: (self: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
		any: (self: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
		where: (self: Tensor, condition: Tensor, y: Tensor) -> Tensor,
		index_select: (self: Tensor, dim: number, indices: Tensor) -> Tensor,
		gather: (self: Tensor, dim: number, index: Tensor) -> Tensor,
		scatter_: (self: Tensor, dim: number, index: Tensor, src: Tensor | number) -> Tensor,
		masked_fill: (self: Tensor, mask: Tensor, value: number) -> Tensor,
		masked_select: (self: Tensor, mask: Tensor) -> Tensor,
		isclose: (self: Tensor, other: Tensor, rtol: number?, atol: number?) -> Tensor,
		allclose: (self: Tensor, other: Tensor, rtol: number?, atol: number?) -> boolean,
		isnan: (self: Tensor) -> Tensor,
		isinf: (self: Tensor) -> Tensor,
		isfinite: (self: Tensor) -> Tensor,
		cdist: (self: Tensor, other: Tensor, p_norm: number?) -> Tensor,
		map: (self: Tensor, fn: UnaryOp) -> Tensor,
		map_: (self: Tensor, fn: UnaryOp) -> Tensor,
		map2: (self: Tensor, other: Tensor, fn: BinaryOp) -> Tensor,
		backward: (self: Tensor, opts: Tensor? | BackwardOptions?, legacyCachePath: boolean?) -> (),
		backward_async: (self: Tensor, opts: Tensor? | BackwardOptions?, legacyCachePath: boolean?) -> PromiseType,
		zero_grad: (self: Tensor) -> (),
		release_grad: (self: Tensor) -> boolean,
		requires_grad_: (self: Tensor, flag: boolean) -> Tensor,
		retain_grad: (self: Tensor) -> Tensor,
		set_config: (self: Tensor, config: TensorConfig) -> Tensor,
		get_config: (self: Tensor) -> TensorConfig,
		compile: (self: Tensor) -> Tensor,
		to_table: (self: Tensor) -> {number},
		to_nested_table: (self: Tensor) -> NestedTable | number,
		_denseFlatView: (self: Tensor) -> Tensor,
		abs_: (self: Tensor) -> Tensor,
		acos: (self: Tensor) -> Tensor,
		acosh: (self: Tensor) -> Tensor,
		angle: (self: Tensor) -> Tensor,
		argsort: (self: Tensor, dim: number?, descending: boolean?) -> Tensor,
		as_strided: (self: Tensor, size: Shape, stride: Shape, storageOffset: number?) -> Tensor,
		asin: (self: Tensor) -> Tensor,
		asinh: (self: Tensor) -> Tensor,
		atan: (self: Tensor) -> Tensor,
		atan2: (self: Tensor, other: Tensor | number) -> Tensor,
		atanh: (self: Tensor) -> Tensor,
		bernoulli_: (self: Tensor, p: number?) -> Tensor,
		bfloat16: (self: Tensor) -> Tensor,
		bincount: (self: Tensor, minlength: number?, weights: Tensor?) -> Tensor,
		bool: (self: Tensor) -> Tensor,
		bucketize: (self: Tensor, boundaries: Tensor, right: boolean?) -> Tensor,
		byte: (self: Tensor) -> Tensor,
		cauchy_: (self: Tensor, median: number?, sigma: number?) -> Tensor,
		char: (self: Tensor) -> Tensor,
		clamp_: (self: Tensor, min: number?, max: number?) -> Tensor,
		conj: (self: Tensor) -> Tensor,
		copysign: (self: Tensor, other: Tensor | number) -> Tensor,
		cosh: (self: Tensor) -> Tensor,
		cummax: (self: Tensor, dim: number?) -> (Tensor, Tensor),
		cummin: (self: Tensor, dim: number?) -> (Tensor, Tensor),
		cumprod: (self: Tensor, dim: number) -> Tensor,
		deg2rad: (self: Tensor) -> Tensor,
		detach_: (self: Tensor) -> Tensor,
		diff: (self: Tensor, n: number?, dim: number?, prepend: Tensor?, append: Tensor?) -> Tensor,
		dim: (self: Tensor) -> number,
		double: (self: Tensor) -> Tensor,
		elemOffset: (self: Tensor) -> number,
		exp2: (self: Tensor) -> Tensor,
		exp_: (self: Tensor) -> Tensor,
		exponential_: (self: Tensor, lambd: number?) -> Tensor,
		flip: (self: Tensor, dims: {number}?) -> Tensor,
		fliplr: (self: Tensor) -> Tensor,
		flipud: (self: Tensor) -> Tensor,
		float: (self: Tensor) -> Tensor,
		fmod: (self: Tensor, other: Tensor | number) -> Tensor,
		geometric_: (self: Tensor, p: number?) -> Tensor,
		getByteSize: (self: Tensor) -> number,
		half: (self: Tensor) -> Tensor,
		heaviside: (self: Tensor, values: Tensor | number) -> Tensor,
		histc: (self: Tensor, bins: number?, min: number?, max: number?) -> Tensor,
		hypot: (self: Tensor, other: Tensor | number) -> Tensor,
		imag: (self: Tensor) -> Tensor,
		index_add: (self: Tensor, dim: number, index: Tensor, src: Tensor) -> Tensor,
		index_copy: (self: Tensor, dim: number, index: Tensor, source: Tensor) -> Tensor,
		index_fill: (self: Tensor, dim: number, index: Tensor, value: number) -> Tensor,
		index_put: (self: Tensor, indices: Tensor | {Tensor}, values: Tensor | number, accumulate: boolean?) -> Tensor,
		int: (self: Tensor) -> Tensor,
		is_leaf: (self: Tensor) -> boolean,
		kthvalue: (self: Tensor, k: number, dim: number?) -> (Tensor, Tensor),
		ldexp: (self: Tensor, other: Tensor | number) -> Tensor,
		log_normal_: (self: Tensor, mean: number?, std: number?) -> Tensor,
		log_softmax: (self: Tensor, dim: number?) -> Tensor,
		logaddexp: (self: Tensor, other: Tensor | number) -> Tensor,
		logcumsumexp: (self: Tensor, dim: number?) -> Tensor,
		logsumexp: (self: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
		long: (self: Tensor) -> Tensor,
		masked_fill_: (self: Tensor, mask: Tensor, value: number) -> Tensor,
		masked_scatter: (self: Tensor, mask: Tensor, source: Tensor) -> Tensor,
		median: (self: Tensor, dim: number?) -> (Tensor, Tensor),
		mm: (self: Tensor, other: Tensor) -> Tensor,
		mode: (self: Tensor, dim: number?, keepdim: boolean?) -> (Tensor, Tensor),
		nanargmax: (self: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
		nanargmin: (self: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
		nanmedian: (self: Tensor, dim: number?, keepdim: boolean?) -> (Tensor, Tensor?),
		nanquantile: (self: Tensor, q: number | Tensor, dim: number?, keepdim: boolean?) -> Tensor,
		nanstd: (self: Tensor, dim: number?, unbiased: boolean?, keepdim: boolean?) -> Tensor,
		nanvar: (self: Tensor, dim: number?, unbiased: boolean?, keepdim: boolean?) -> Tensor,
		neg_: (self: Tensor) -> Tensor,
		nonzero: (self: Tensor, asTuple: boolean?) -> Tensor | {Tensor},
		normal_: (self: Tensor, mean: number?, std: number?) -> Tensor,
		numBytes: (self: Tensor) -> number,
		pdist: (self: Tensor, p: number?) -> Tensor,
		pow_: (self: Tensor, exponent: number) -> Tensor,
		rad2deg: (self: Tensor) -> Tensor,
		random_: (self: Tensor, from: number?, to: number?) -> Tensor,
		real: (self: Tensor) -> Tensor,
		register_hook: (self: Tensor, hook: (Tensor) -> Tensor?) -> { remove: () -> () },
		relu: (self: Tensor) -> Tensor,
		relu_: (self: Tensor) -> Tensor,
		remainder: (self: Tensor, other: Tensor | number) -> Tensor,
		repeat_interleave: (self: Tensor, repeats: Tensor | number | {number}, dim: number?) -> Tensor,
		["repeat"]: (self: Tensor, ...SizeArg) -> Tensor,
		rsqrt: (self: Tensor) -> Tensor,
		scatter: (self: Tensor, dim: number, index: Tensor, srcOrValue: Tensor | number, reduce: string?) -> Tensor,
		scatter_add: (self: Tensor, dim: number, index: Tensor, src: Tensor) -> Tensor,
		searchsorted: (self: Tensor, values: Tensor | number, opts: boolean | SearchSortedOptions?) -> Tensor,
		short: (self: Tensor) -> Tensor,
		sigmoid: (self: Tensor) -> Tensor,
		sigmoid_: (self: Tensor) -> Tensor,
		sinc: (self: Tensor) -> Tensor,
		sinh: (self: Tensor) -> Tensor,
		softmax: (self: Tensor, dim: number?) -> Tensor,
		sort: (self: Tensor, dim: number?, descending: boolean?) -> (Tensor, Tensor),
		sqrt_: (self: Tensor) -> Tensor,
		squeeze_: (self: Tensor, dim: number?) -> Tensor,
		stride: (self: Tensor, dim: number?) -> number | {number},
		take: (self: Tensor, index: Tensor) -> Tensor,
		take_along_dim: (self: Tensor, indices: Tensor, dim: number?) -> Tensor,
		tanh: (self: Tensor) -> Tensor,
		tanh_: (self: Tensor) -> Tensor,
		to: (self: Tensor, dtype: DType | string) -> Tensor,
		tolist: (self: Tensor) -> NestedTable | number,
		topk: (self: Tensor, k: number, dim: number?, largest: boolean?, sorted: boolean?) -> (Tensor, Tensor),
		transpose_: (self: Tensor, dim0: number, dim1: number) -> Tensor,
		tril_: (self: Tensor, k: number?) -> Tensor,
		triu_: (self: Tensor, k: number?) -> Tensor,
		trunc: (self: Tensor) -> Tensor,
		type_as: (self: Tensor, other: Tensor) -> Tensor,
		unflatten: (self: Tensor, dim: number, sizes: number | Shape) -> Tensor,
		uniform_: (self: Tensor, from: number?, to: number?) -> Tensor,
		unique: (self: Tensor, sorted: boolean | UniqueOptions?, return_inverse: boolean?, return_counts: boolean?, dim: number?) -> (Tensor, Tensor?, Tensor?),
		unique_consecutive: (self: Tensor, return_inverse: boolean?, return_counts: boolean?, dim: number?) -> (Tensor, Tensor?, Tensor?),
		unsqueeze_: (self: Tensor, dim: number) -> Tensor,
		view_as_complex: (self: Tensor) -> ComplexTensor,
		to_buffer: (self: Tensor) -> buffer,
		toString: (self: Tensor, precision: number?) -> string,
		nbytes: (self: Tensor) -> number,
		logical_bytes: (self: Tensor) -> number,
		byteCount: (self: Tensor) -> number,
		getByteCount: (self: Tensor) -> number,
		byteSize: (self: Tensor) -> number,
		elementSize: (self: Tensor) -> number,
		debug: (self: Tensor) -> TensorDebugInfo,
	},
	{} :: {
		__add: (a: Tensor, b: Tensor | number) -> Tensor,
		__sub: (a: Tensor, b: Tensor | number) -> Tensor,
		__mul: (a: Tensor, b: Tensor | number) -> Tensor,
		__div: (a: Tensor, b: Tensor | number) -> Tensor,
		__pow: (a: Tensor, b: number) -> Tensor,
		__unm: (a: Tensor) -> Tensor,
		__eq: (a: Tensor, b: Tensor) -> boolean,
		__tostring: (a: Tensor) -> string,
		__len: (a: Tensor) -> number,
		__call: (a: Tensor) -> Tensor,
	}
))

-- Public snapshot returned by Tensor:debug(). Shape, strides, lists, saved keys and config
-- override tables are copies; tensor, buffer, storage, hook and signal values are live
-- references, and `raw` maps every raw key to its live value.
export type TensorDebugSignalRef = Signal<Tensor> | OpRecordedSignal | AsyncCompleteSignal

export type TensorDebugRawValue =
	number
	| boolean
	| string
	| buffer
	| Tensor
	| Shape
	| Strides
	| TensorConfig
	| StorageHandle
	| SavedValues
	| GradCacheEntry
	| Signal<Tensor>
	| OpRecordedSignal
	| AsyncCompleteSignal
	| ((Tensor, Tensor) -> {Tensor?})
	| ((Tensor) -> Tensor?)
	| {TensorDebugRawValue}
	| {[string]: TensorDebugRawValue}

export type TensorDebugSignalInfo = {
	present: boolean,
	stats: Flux.SignalStats?,
	signal: TensorDebugSignalRef?,
}

export type TensorDebugStorage = {
	present: boolean,
	refCount: number,
	byteSize: number,
	chunkSize: number,
	chunkCount: number,
	hver: number,
	logicalBytes: number,
	statistics: StorageStatistics,
	isView: boolean,
	viewBase: Tensor?,
}

export type TensorDebugFields = {
	shape: Shape,
	strides: Strides,
	numel: number,
	ndim: number,
	offset: number,
	dtype: DType,
	device: Device,
	layout: Layout,
	memoryFormat: MemoryFormat,
	requires_grad: boolean,
	grad: Tensor?,
	retain_grad: boolean,
	version: number,
	destroyed: boolean,
	compiled: boolean,
	constant: number?,
	op: string?,
	childrenCount: number,
	hasBackward: boolean,
	savedKeys: {string},
	releaseOnGraphFree: boolean?,
	graphFreed: boolean?,
	configOverride: TensorConfig?,
	data: buffer?,
	storageHandle: StorageHandle?,
	hookCount: number,
	viewBase: Tensor?,
}

export type TensorDebugInfo = {
	shape: Shape,
	strides: Strides,
	numel: number,
	ndim: number,
	offset: number,
	dtype: DType,
	device: Device,
	layout: Layout,
	memoryFormat: MemoryFormat,
	requires_grad: boolean,
	grad: Tensor?,
	version: number,
	destroyed: boolean,
	compiled: boolean,
	retain_grad: boolean,
	op: string?,
	fields: TensorDebugFields,
	keys: {string},
	keyTypes: {[string]: string},
	raw: {[string]: TensorDebugRawValue},
	methods: {string},
	methodCount: number,
	signals: {[string]: TensorDebugSignalInfo},
	signalNames: {string},
	storage: TensorDebugStorage,
	hooks: number,
}

--////////////////////////////////////////////////////////////////////
-- PUBLIC CALL-SHAPE ALIASES (root helpers and public methods)
--////////////////////////////////////////////////////////////////////

-- One numeric tensor or one tensor with the same shape.
export type TensorOrNumber = Tensor | number
export type TensorScalar = Tensor | number | boolean
-- Raw Luau values accepted as tensor data: numbers, booleans, nested tables, or a tensor.
export type TensorData = number | boolean | {TensorData} | Tensor
-- A dtype enum value or its string name (for example "float32").
export type DTypeSpec = DType | string
-- A device enum value or its string name (for example "cpu").
export type DeviceSpec = Device | string
-- One integer or a short list of integers for dim, shape, size, stride, or padding.
export type DimArg = number | {number}
export type SizeArg = number | {number}
export type ShapeArg = number | Shape
-- The reduction name accepted by loss and reduction helpers.
export type ReductionName = "none" | "mean" | "sum"

-- Complex values are stored as two real tensors because LewaTorch has no complex dtype.
export type ComplexTensor = { real: Tensor, imag: Tensor }

-- Common option tables.
export type TensorOptions = {
	dtype: DTypeSpec?,
	device: DeviceSpec?,
	requires_grad: boolean?,
	retain_grad: boolean?,
	layout: Layout?,
	memoryFormat: MemoryFormat?,
	pin_memory: boolean?,
}

export type UniqueOptions = {
	sorted: boolean?,
	return_inverse: boolean?,
	return_counts: boolean?,
	dim: number?,
}

export type SearchSortedOptions = {
	right: boolean?,
	side: ("left" | "right")?,
	out_int32: boolean?,
	sorter: Tensor?,
}

export type GradientSpacingOptions = {
	spacing: number | {number}?,
	dim: number | {number}?,
	edge_order: number?,
}

export type PrintOptions = {
	precision: number?,
	threshold: number?,
	edgeitems: number?,
	linewidth: number?,
	profile: string?,
}

export type FloatInfo = {
	dtype: DType,
	eps: number,
	min: number,
	max: number,
	tiny: number,
	smallest_normal: number,
	resolution: number,
	bits: number,
	epsneg: number,
	machep: number,
}

export type IntInfo = {
	dtype: DType,
	min: number,
	max: number,
	bits: number,
}

-- Values saved by LewaTorch.save and returned by LewaTorch.load.
export type SerializedValue = number | string | boolean | Tensor | {SerializedValue} | {[string]: SerializedValue}

-- Arguments accepted by tensor factory and random distribution functions.
export type FactoryArg = number | Shape | DTypeSpec | DeviceSpec | Tensor | TensorOptions

-- Argument accepted by dtype promotion and result-type helpers.
export type DTypeOperand = Tensor | DTypeSpec

-- Argument accepted by list-style stacking and concatenation helpers.
export type TensorSequence = {Tensor}

-- Root helpers that init.luau attaches through dynamic loops.
-- Keep this list in sync with the keys Extra.static / RootExtra add at runtime:
-- a name missing here compiles at runtime but does not appear in Studio completion.
export type RootExtraAPI = {
	abs: (input: Tensor) -> Tensor,
	acos: (input: Tensor) -> Tensor,
	acosh: (input: Tensor) -> Tensor,
	adaptive_avg_pool1d: (input: Tensor, output_size: number) -> Tensor,
	adaptive_max_pool1d: (input: Tensor, output_size: number) -> Tensor,
	add: (input: Tensor, other: TensorOrNumber, alpha: number?) -> Tensor,
	addbmm: (input: Tensor, batch1: Tensor, batch2: Tensor, beta: number?, alpha: number?) -> Tensor,
	addcdiv: (input: Tensor, t1: Tensor, t2: Tensor, value: number?) -> Tensor,
	addcmul: (input: Tensor, t1: Tensor, t2: Tensor, value: number?) -> Tensor,
	addmm: (input: Tensor, mat1: Tensor, mat2: Tensor, beta: number?, alpha: number?) -> Tensor,
	addmv: (input: Tensor, mat: Tensor, vec: Tensor, beta: number?, alpha: number?) -> Tensor,
	addr: (input: Tensor, vec1: Tensor, vec2: Tensor, beta: number?, alpha: number?) -> Tensor,
	all: (input: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
	allclose: (input: Tensor, other: Tensor, rtol: number?, atol: number?, equal_nan: boolean?) -> boolean,
	alpha_dropout: (input: Tensor, p: number?, training: boolean?) -> Tensor,
	amax: (input: Tensor, dim: DimArg?, keepdim: boolean?) -> Tensor,
	amin: (input: Tensor, dim: DimArg?, keepdim: boolean?) -> Tensor,
	aminmax: (input: Tensor, dim: number?, keepdim: boolean?) -> (Tensor, Tensor),
	angle: (input: Tensor) -> Tensor,
	any: (input: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
	are_deterministic_algorithms_enabled: () -> boolean,
	argmax: (input: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
	argmin: (input: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
	argsort: (input: Tensor, dim: number?, descending: boolean?) -> Tensor,
	argwhere: (input: Tensor) -> Tensor,
	as_strided: (input: Tensor, size: Shape, stride: Shape, storageOffset: number?) -> Tensor,
	as_tensor: (data: TensorData, dtype: DTypeSpec?, device: DeviceSpec?) -> Tensor,
	asarray: (data: TensorData, dtype: DTypeSpec?, device: DeviceSpec?) -> Tensor,
	asin: (input: Tensor) -> Tensor,
	asinh: (input: Tensor) -> Tensor,
	atan: (input: Tensor) -> Tensor,
	atan2: (a: Tensor | number, b: Tensor | number) -> Tensor,
	atanh: (input: Tensor) -> Tensor,
	atleast_1d: (...Tensor) -> Tensor | {Tensor},
	atleast_2d: (...Tensor) -> Tensor | {Tensor},
	atleast_3d: (...Tensor) -> Tensor | {Tensor},
	avg_pool1d: (input: Tensor, kernel_size: number, stride: number?, padding: number?, ceil_mode: boolean?, count_include_pad: boolean?) -> Tensor,
	baddbmm: (input: Tensor, batch1: Tensor, batch2: Tensor, beta: number?, alpha: number?) -> Tensor,
	bartlett_window: (window_length: number, periodic: boolean?, dtype: DTypeSpec?) -> Tensor,
	bernoulli: (input_or_p: Tensor | number, p_or_shape: number | Shape?, shape: Shape?, dtype: DTypeSpec?) -> Tensor,
	bilinear: (input1: Tensor, input2: Tensor, weight: Tensor, bias: Tensor?) -> Tensor,
	binary_cross_entropy_with_logits: (input: Tensor, target: Tensor) -> Tensor,
	bincount: (input: Tensor, weightsOrMinlength: Tensor | number?, minlength: number?) -> Tensor,
	bitwise_and: (a: TensorOrNumber, b: TensorOrNumber) -> Tensor,
	bitwise_left_shift: (a: TensorOrNumber, b: TensorOrNumber) -> Tensor,
	bitwise_not: (input: Tensor) -> Tensor,
	bitwise_or: (a: TensorOrNumber, b: TensorOrNumber) -> Tensor,
	bitwise_right_shift: (a: TensorOrNumber, b: TensorOrNumber) -> Tensor,
	bitwise_xor: (a: TensorOrNumber, b: TensorOrNumber) -> Tensor,
	blackman_window: (window_length: number, periodic: boolean?, dtype: DTypeSpec?) -> Tensor,
	block_diag: (...Tensor) -> Tensor,
	bmm: (input: Tensor, other: Tensor) -> Tensor,
	broadcast_shapes: (...Shape) -> Shape,
	broadcast_tensors: (...Tensor) -> {Tensor},
	broadcast_to: (input: Tensor, ...ShapeArg) -> Tensor,
	bucketize: (input: Tensor, boundaries: Tensor, right: boolean?) -> Tensor,
	can_cast: (from: DTypeSpec | Tensor, to: DTypeSpec | Tensor, casting: string?) -> boolean,
	cartesian_prod: (...Tensor) -> Tensor,
	cauchy: (...FactoryArg) -> Tensor,
	cdist: (input: Tensor, other: Tensor, p: number?) -> Tensor,
	ceil: (input: Tensor) -> Tensor,
	celu: (input: Tensor, alpha: number?) -> Tensor,
	chain_matmul: (...Tensor) -> Tensor,
	cholesky: (A: Tensor, upper: boolean?) -> Tensor,
	cholesky_ex: (A: Tensor, upper: boolean?, check_errors: boolean?) -> (Tensor, Tensor),
	cholesky_inverse: (L: Tensor, upper: boolean?) -> Tensor,
	cholesky_solve: (B: Tensor, L: Tensor, upper: boolean?) -> Tensor,
	chunk: (input: Tensor, chunks: number, dim: number?) -> {Tensor},
	clamp: (input: Tensor, min_value: TensorOrNumber?, max_value: TensorOrNumber?) -> Tensor,
	clamp_max: (input: Tensor, max_value: TensorOrNumber) -> Tensor,
	clamp_min: (input: Tensor, min_value: TensorOrNumber) -> Tensor,
	clip: (input: Tensor, min_value: TensorOrNumber?, max_value: TensorOrNumber?) -> Tensor,
	clone: (input: Tensor) -> Tensor,
	column_stack: (tensors: {Tensor}) -> Tensor,
	combinations: (input: Tensor, r: number?, withReplacement: boolean?) -> Tensor,
	concat: (tensors: {Tensor}, dim: number?) -> Tensor,
	concatenate: (tensors: {Tensor}, dim: number?) -> Tensor,
	cond: (A: Tensor, p: number | string?) -> Tensor,
	conj: (input: Tensor) -> Tensor,
	contiguous: (input: Tensor) -> Tensor,
	conv1d: (input: Tensor, weight: Tensor, bias: Tensor?, stride: number?, padding: number?, dilation: number?, groups: number?) -> Tensor,
	conv2d: (input: Tensor, weight: Tensor, bias: Tensor?, stride: SizeArg?, padding: SizeArg?, dilation: SizeArg?, groups: number?) -> Tensor,
	conv3d: (input: Tensor, weight: Tensor, bias: Tensor?, stride: SizeArg?, padding: SizeArg?, dilation: SizeArg?, groups: number?) -> Tensor,
	conv_transpose1d: (input: Tensor, weight: Tensor, bias: Tensor?, stride: number?, padding: number?, output_padding: number?, groups: number?, dilation: number?) -> Tensor,
	conv_transpose2d: (input: Tensor, weight: Tensor, bias: Tensor?, stride: SizeArg?, padding: SizeArg?, output_padding: SizeArg?, groups: number?, dilation: SizeArg?) -> Tensor,
	conv_transpose3d: (input: Tensor, weight: Tensor, bias: Tensor?, stride: SizeArg?, padding: SizeArg?, output_padding: SizeArg?, groups: number?, dilation: SizeArg?) -> Tensor,
	copysign: (a: Tensor | number, b: Tensor | number) -> Tensor,
	corrcoef: (x: Tensor, rowvar: boolean?) -> Tensor,
	cos: (input: Tensor) -> Tensor,
	cosh: (input: Tensor) -> Tensor,
	cosine_embedding_loss: (input1: Tensor, input2: Tensor, target: Tensor, margin: number?) -> Tensor,
	cosine_similarity: (input1: Tensor, input2: Tensor, dim: number?, eps: number?) -> Tensor,
	cosine_window: (window_length: number, sym: boolean?, dtype: DTypeSpec?) -> Tensor,
	count_nonzero: (input: Tensor, dim: number?) -> Tensor,
	cov: (x: Tensor, rowvar: boolean?, fweights: Tensor?, aweights: Tensor?) -> Tensor,
	cross: (a: Tensor, b: Tensor, dim: number?) -> Tensor,
	ctc_loss: (log_probs: Tensor, targets: Tensor, input_lengths: Tensor, target_lengths: Tensor, blank: number?, reduction: ReductionName?) -> Tensor,
	cummax: (input: Tensor, dim: number?) -> (Tensor, Tensor),
	cummin: (input: Tensor, dim: number?) -> (Tensor, Tensor),
	cumprod: (input: Tensor, dim: number?) -> Tensor,
	cumsum: (input: Tensor, dim: number?) -> Tensor,
	deg2rad: (input: Tensor) -> Tensor,
	det: (A: Tensor) -> Tensor,
	detach: (input: Tensor) -> Tensor,
	diag: (input: Tensor, diagonal: number?) -> Tensor,
	diag_embed: (input: Tensor, offset: number?) -> Tensor,
	diagflat: (input: Tensor, offset: number?) -> Tensor,
	diagonal: (input: Tensor, offset: number?, dim1: number?, dim2: number?) -> Tensor,
	diff: (input: Tensor, n: number?, dim: number?, prepend: Tensor?, append: Tensor?) -> Tensor,
	digamma: (input: Tensor) -> Tensor,
	div: (input: Tensor, other: TensorOrNumber) -> Tensor,
	dot: (input: Tensor, other: Tensor) -> Tensor,
	dropout: (input: Tensor, p: number?, training: boolean?, rng: (() -> number)?) -> Tensor,
	dsplit: (input: Tensor, sections: number | {number}) -> {Tensor},
	dstack: (tensors: {Tensor}) -> Tensor,
	eig: (A: Tensor) -> (Tensor, Tensor),
	eigh: (A: Tensor) -> (Tensor, Tensor),
	eigvals: (A: Tensor) -> Tensor,
	eigvalsh: (A: Tensor) -> Tensor,
	embedding: (weight: Tensor, indices: Tensor) -> Tensor,
	empty: (...FactoryArg) -> Tensor,
	empty_like: (input: Tensor, opts: TensorOptions?) -> Tensor,
	empty_strided: (shape: Shape, strides: Shape, opts: TensorOptions?) -> Tensor,
	entr: (input: Tensor) -> Tensor,
	eq: (input: Tensor, other: Tensor | number) -> Tensor,
	equal: (a: Tensor, b: Tensor) -> boolean,
	erf: (input: Tensor) -> Tensor,
	erfc: (input: Tensor) -> Tensor,
	erfcx: (input: Tensor) -> Tensor,
	erfinv: (input: Tensor) -> Tensor,
	exp: (input: Tensor) -> Tensor,
	exp2: (input: Tensor) -> Tensor,
	expand_as: (input: Tensor, other: Tensor) -> Tensor,
	expit: (x: Tensor) -> Tensor,
	expm1: (input: Tensor) -> Tensor,
	exponential: (...FactoryArg) -> Tensor,
	exponential_window: (window_length: number, center: number?, tau: number?, sym: boolean?, dtype: DTypeSpec?) -> Tensor,
	feature_alpha_dropout: (input: Tensor, p: number?, training: boolean?) -> Tensor,
	fft2: (input: Tensor | ComplexTensor, s: number | Shape?, dim: DimArg?, norm: string?) -> ComplexTensor,
	fftfreq: (n: number, d: number?, dtype: DTypeSpec?) -> Tensor,
	fftn: (input: Tensor | ComplexTensor, s: number | Shape?, dims: DimArg?, norm: string?) -> ComplexTensor,
	fftshift: (input: Tensor | ComplexTensor, dim: DimArg?) -> Tensor | ComplexTensor,
	finfo: (dtype_or_tensor: DTypeSpec | Tensor) -> FloatInfo,
	flatten: (input: Tensor, start_dim: number?, end_dim: number?) -> Tensor,
	flip: (input: Tensor, dims: DimArg?) -> Tensor,
	fliplr: (input: Tensor) -> Tensor,
	flipud: (input: Tensor) -> Tensor,
	floor: (input: Tensor) -> Tensor,
	floor_divide: (a: Tensor | number, b: Tensor | number) -> Tensor,
	fmax: (a: Tensor | number, b: Tensor | number) -> Tensor,
	fmin: (a: Tensor | number, b: Tensor | number) -> Tensor,
	fmod: (a: Tensor | number, b: Tensor | number) -> Tensor,
	frac: (input: Tensor) -> Tensor,
	frexp: (input: Tensor) -> (Tensor, Tensor),
	from_numpy: (data: TensorData, dtype: DTypeSpec?, device: DeviceSpec?) -> Tensor,
	full_like: (input: Tensor, fill_value: number, opts: TensorOptions?) -> Tensor,
	gammaln: (input: Tensor) -> Tensor,
	gather: (input: Tensor, dim: number, index: Tensor) -> Tensor,
	gaussian_window: (window_length: number, std: number, sym: boolean?, dtype: DTypeSpec?) -> Tensor,
	gcd: (input: Tensor, other: Tensor, opts: TensorOptions?) -> Tensor,
	ge: (input: Tensor, other: Tensor | number) -> Tensor,
	general_cosine_window: (window_length: number, a: {number}, sym: boolean?, dtype: DTypeSpec?) -> Tensor,
	general_hamming_window: (window_length: number, alpha: number, sym: boolean?, dtype: DTypeSpec?) -> Tensor,
	geometric: (...FactoryArg) -> Tensor,
	ger: (a: Tensor, b: Tensor) -> Tensor,
	get_default_dtype: () -> DType,
	get_flush_denormal: () -> boolean,
	get_num_interop_threads: () -> number,
	get_num_threads: () -> number,
	get_printoptions: () -> PrintOptions,
	get_rng_state: () -> number?,
	gradient: (input: Tensor, spacing: number | {number} | GradientSpacingOptions?, dim: DimArg?, edge_order: number?) -> Tensor | {Tensor},
	group_norm: (input: Tensor, num_groups: number, weight: Tensor?, bias: Tensor?, eps: number?) -> Tensor,
	gt: (input: Tensor, other: Tensor | number) -> Tensor,
	hamming_window: (window_length: number, periodic: boolean?, alpha: number?, beta: number?, dtype: DTypeSpec?) -> Tensor,
	hann_window: (window_length: number, periodic: boolean?, dtype: DTypeSpec?) -> Tensor,
	heaviside: (input: Tensor, values: Tensor | number) -> Tensor,
	hfft: (input: Tensor | ComplexTensor, n: number?, dim: number?, norm: string?) -> Tensor,
	hinge_embedding_loss: (input: Tensor, target: Tensor, margin: number?) -> Tensor,
	histc: (input: Tensor, bins: number?, min: number?, max: number?) -> Tensor,
	histogram: (input: Tensor, bins: number?, min: number?, max: number?) -> Tensor,
	householder_product: (A: Tensor, tau: Tensor) -> Tensor,
	hsplit: (input: Tensor, sections: number | {number}) -> {Tensor},
	hstack: (tensors: {Tensor}) -> Tensor,
	hypot: (a: Tensor | number, b: Tensor | number) -> Tensor,
	i0: (input: Tensor) -> Tensor,
	i1: (input: Tensor) -> Tensor,
	ifft: (input: Tensor | ComplexTensor, n: number?, dim: number?, norm: string?) -> ComplexTensor,
	ifft2: (input: Tensor | ComplexTensor, s: number | Shape?, dim: DimArg?, norm: string?) -> ComplexTensor,
	ifftn: (input: Tensor | ComplexTensor, s: number | Shape?, dims: DimArg?, norm: string?) -> ComplexTensor,
	ifftshift: (input: Tensor | ComplexTensor, dim: DimArg?) -> Tensor | ComplexTensor,
	ihfft: (input: Tensor | ComplexTensor, n: number?, dim: number?, norm: string?) -> ComplexTensor,
	iinfo: (dtype_or_tensor: DTypeSpec | Tensor) -> IntInfo,
	imag: (input: Tensor) -> Tensor,
	index_add: (input: Tensor, dim: number, index: Tensor, source: Tensor, alpha: number?) -> Tensor,
	index_copy: (input: Tensor, dim: number, index: Tensor, source: Tensor) -> Tensor,
	index_fill: (input: Tensor, dim: number, index: Tensor, value: number) -> Tensor,
	index_put: (input: Tensor, indices: Tensor | {Tensor}, values: Tensor | number, accumulate: boolean?) -> Tensor,
	index_select: (input: Tensor, dim: number, index: Tensor) -> Tensor,
	inference_mode: <T>(fn: () -> T) -> T,
	initial_seed: () -> number?,
	inner: (a: Tensor, b: Tensor) -> Tensor,
	inv: (A: Tensor) -> Tensor,
	inv_ex: (A: Tensor, check_errors: boolean?) -> (Tensor, Tensor),
	inverse: (A: Tensor) -> Tensor,
	irfft: (input: Tensor | ComplexTensor, n: number?, dim: number?, norm: string?) -> Tensor,
	irfft2: (input: Tensor | ComplexTensor, s: number | Shape?, dim: DimArg?, norm: string?) -> Tensor,
	irfftn: (input: Tensor | ComplexTensor, s: number | Shape?, dims: DimArg?, norm: string?) -> Tensor,
	is_complex: (input: Tensor) -> boolean,
	is_conj: (input: Tensor) -> boolean,
	is_floating_point: (input: Tensor) -> boolean,
	is_inference_mode_enabled: () -> boolean,
	is_neg: (input: Tensor) -> boolean,
	is_nonzero: (input: Tensor) -> boolean,
	is_signed: (input: Tensor) -> boolean,
	isclose: (input: Tensor, other: Tensor, rtol: number?, atol: number?, equal_nan: boolean?) -> Tensor,
	isfinite: (input: Tensor) -> Tensor,
	isin: (elements: Tensor, testElements: Tensor, assumeUnique: boolean?, invert: boolean?) -> Tensor,
	isinf: (input: Tensor) -> Tensor,
	isnan: (input: Tensor) -> Tensor,
	isneginf: (input: Tensor) -> Tensor,
	isposinf: (input: Tensor) -> Tensor,
	isreal: (input: Tensor) -> Tensor,
	istft: (input: ComplexTensor, n_fft: number, hop_length: number?, win_length: number?, window: Tensor | {number}?, center: boolean?, length: number?, normalized: boolean?, onesided: boolean?) -> Tensor,
	kaiser_window: (window_length: number, periodic: boolean?, beta: number?, dtype: DTypeSpec?) -> Tensor,
	kl_div: (input: Tensor, target: Tensor) -> Tensor,
	kron: (input: Tensor, other: Tensor) -> Tensor,
	kthvalue: (input: Tensor, k: number, dim: number?, keepdim: boolean?) -> (Tensor, Tensor),
	lanczos_window: (window_length: number, sym: boolean?, dtype: DTypeSpec?) -> Tensor,
	layer_norm: (input: Tensor, normalized_shape: Shape, weight: Tensor?, bias: Tensor?, eps: number?) -> Tensor,
	lcm: (input: Tensor, other: Tensor, opts: TensorOptions?) -> Tensor,
	ldexp: (input: Tensor, other: Tensor) -> Tensor,
	ldl_factor: (A: Tensor) -> (Tensor, Tensor),
	ldl_factor_ex: (A: Tensor, hermitian: boolean?, check_errors: boolean?) -> (Tensor, Tensor, Tensor),
	ldl_solve: (LD: Tensor, pivots: Tensor, B: Tensor, ...number) -> Tensor,
	le: (input: Tensor, other: Tensor | number) -> Tensor,
	lerp: (start: Tensor, endTensor: Tensor, weight: Tensor | number) -> Tensor,
	lexsort: (keys: {Tensor}, dim: number?) -> Tensor,
	lgamma: (input: Tensor) -> Tensor,
	load: (source: string | buffer) -> SerializedValue,
	log: (input: Tensor, base: TensorOrNumber?) -> Tensor,
	log10: (input: Tensor) -> Tensor,
	log1p: (input: Tensor) -> Tensor,
	log2: (input: Tensor) -> Tensor,
	log_ndtr: (input: Tensor) -> Tensor,
	log_normal: (...FactoryArg) -> Tensor,
	log_softmax: (input: Tensor, dim: number?) -> Tensor,
	logaddexp: (a: Tensor | number, b: Tensor | number) -> Tensor,
	logaddexp2: (a: Tensor | number, b: Tensor | number) -> Tensor,
	logcumsumexp: (input: Tensor, dim: number?) -> Tensor,
	logdet: (A: Tensor) -> Tensor,
	logical_and: (a: Tensor | number, b: Tensor | number) -> Tensor,
	logical_not: (input: Tensor) -> Tensor,
	logical_or: (a: Tensor | number, b: Tensor | number) -> Tensor,
	logical_xor: (a: Tensor | number, b: Tensor | number) -> Tensor,
	logit: (x: Tensor, eps: number?) -> Tensor,
	logspace: (start: number, stop: number, steps: number, base: number?, dtype: DTypeSpec?) -> Tensor,
	logsumexp: (input: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
	lstsq: (A: Tensor, B: Tensor, rcond: number?, driver: string?) -> (Tensor, Tensor, number, Tensor),
	lt: (input: Tensor, other: Tensor | number) -> Tensor,
	lu: (A: Tensor) -> (Tensor, Tensor, Tensor),
	lu_factor: (A: Tensor) -> (Tensor, Tensor),
	lu_factor_ex: (A: Tensor, pivot: boolean?, check_errors: boolean?) -> (Tensor, Tensor, Tensor),
	lu_solve: (B: Tensor, LU: Tensor, pivots: Tensor, ...number) -> Tensor,
	lu_unpack: (LU: Tensor, pivots: Tensor, unpack_data: boolean?, unpack_pivots: boolean?) -> (Tensor, Tensor, Tensor),
	manual_seed: (n: number) -> (),
	margin_ranking_loss: (input1: Tensor, input2: Tensor, target: Tensor, margin: number?) -> Tensor,
	masked_fill: (input: Tensor, mask: Tensor, value: number) -> Tensor,
	masked_scatter: (input: Tensor, mask: Tensor, source: Tensor) -> Tensor,
	masked_select: (input: Tensor, mask: Tensor) -> Tensor,
	matmul: (input: Tensor, other: Tensor) -> Tensor,
	matrix_exp: (A: Tensor) -> Tensor,
	matrix_norm: (A: Tensor, ord: number | string?, dim: DimArg?, keepdim: boolean?) -> Tensor,
	matrix_power: (A: Tensor, n: number) -> Tensor,
	matrix_rank: (A: Tensor, rtol: number?, ...number) -> number,
	max: (input: Tensor, dim: number?, keepdim: boolean?) -> (Tensor, Tensor?),
	max_pool1d: (input: Tensor, kernel_size: number, stride: number?, padding: number?, dilation: number?, ceil_mode: boolean?) -> Tensor,
	max_pool2d: (input: Tensor, kernel_size: SizeArg, stride: SizeArg?, padding: SizeArg?, dilation: SizeArg?, ceil_mode: boolean?) -> Tensor,
	max_pool3d: (input: Tensor, kernel_size: SizeArg, stride: SizeArg?, padding: SizeArg?, dilation: SizeArg?, ceil_mode: boolean?) -> Tensor,
	maximum: (a: Tensor | number, b: Tensor | number) -> Tensor,
	maximum_tensor: (a: Tensor, b: Tensor) -> Tensor,
	mean: (input: Tensor, dim: number?, keepdim: boolean?, dtype: DTypeSpec?) -> Tensor,
	median: (input: Tensor, dim: number?) -> (Tensor, Tensor),
	meshgrid: (...Tensor) -> {Tensor},
	min: (input: Tensor, dim: number?, keepdim: boolean?) -> (Tensor, Tensor?),
	minimum: (a: Tensor | number, b: Tensor | number) -> Tensor,
	mm: (input: Tensor, other: Tensor) -> Tensor,
	mode: (input: Tensor, dim: number?, keepdim: boolean?) -> (Tensor, Tensor),
	moveaxis: (input: Tensor, source: DimArg, destination: DimArg) -> Tensor,
	movedim: (input: Tensor, source: DimArg, destination: DimArg) -> Tensor,
	mul: (input: Tensor, other: TensorOrNumber) -> Tensor,
	multi_dot: (tensors: {Tensor}) -> Tensor,
	multinomial: (input: Tensor, num_samples: number, replacement: boolean?, generator: (() -> number)?) -> Tensor,
	mv: (input: Tensor, vec: Tensor) -> Tensor,
	nan_to_num: (input: Tensor, nan: number?, posinf: number?, neginf: number?) -> Tensor,
	nanargmax: (input: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
	nanargmin: (input: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
	nanmean: (input: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
	nanmedian: (input: Tensor, dim: DimArg?, keepdim: boolean?) -> (Tensor, Tensor?),
	nanquantile: (input: Tensor, q: number | Tensor, dim: number?, keepdim: boolean?) -> Tensor,
	nanstd: (input: Tensor, dim: number?, unbiased: boolean?, keepdim: boolean?) -> Tensor,
	nansum: (input: Tensor, dim: number?, keepdim: boolean?) -> Tensor,
	nanvar: (input: Tensor, dim: number?, unbiased: boolean?, keepdim: boolean?) -> Tensor,
	narrow: (input: Tensor, dim: number, start: number, length: number) -> Tensor,
	ndtr: (input: Tensor) -> Tensor,
	ndtri: (input: Tensor) -> Tensor,
	ne: (input: Tensor, other: Tensor | number) -> Tensor,
	neg: (input: Tensor) -> Tensor,
	nextafter: (a: Tensor | number, b: Tensor | number) -> Tensor,
	nonzero: (input: Tensor, as_tuple: boolean | { as_tuple: boolean }?) -> Tensor | {Tensor},
	norm: (A: Tensor, ord: number | string?, dim: DimArg?, keepdim: boolean?) -> Tensor,
	normal: (...FactoryArg) -> Tensor,
	nuclear_norm: (A: Tensor) -> Tensor,
	numel: (input: Tensor) -> number,
	nuttall_window: (window_length: number, sym: boolean?, dtype: DTypeSpec?) -> Tensor,
	ones_like: (input: Tensor, opts: TensorOptions?) -> Tensor,
	outer: (input: Tensor, other: Tensor) -> Tensor,
	pairwise_distance: (x1: Tensor, x2: Tensor, p: number?, eps: number?) -> Tensor,
	pdist: (input: Tensor, p: number?) -> Tensor,
	permute: (input: Tensor, ...DimArg) -> Tensor,
	pinv: (A: Tensor, rcond: number?) -> Tensor,
	pinverse: (A: Tensor, rcond: number?) -> Tensor,
	poisson: (input: Tensor, generator: (() -> number)?) -> Tensor,
	poisson_nll_loss: (input: Tensor, target: Tensor, log_input: boolean?, full: boolean?, eps: number?) -> Tensor,
	polar: (abs: Tensor, angle: Tensor) -> ComplexTensor,
	polygamma: (n: number, x: Tensor) -> Tensor,
	pow: (input: Tensor, exponent: TensorOrNumber) -> Tensor,
	prelu: (input: Tensor, weight: Tensor) -> Tensor,
	prod: (input: Tensor, dim: number?, keepdim: boolean?, dtype: DTypeSpec?) -> Tensor,
	promote_types: (a: DTypeSpec, b: DTypeSpec) -> DType,
	psi: (input: Tensor) -> Tensor,
	qr: (A: Tensor, mode: string?) -> (Tensor, Tensor),
	quantile: (input: Tensor, q: number | Tensor, dim: number?, keepdim: boolean?) -> Tensor,
	rad2deg: (input: Tensor) -> Tensor,
	rand_like: (input: Tensor, opts: TensorOptions?) -> Tensor,
	randint_like: (input: Tensor, low: number | TensorOptions?, high: number?, opts: TensorOptions?) -> Tensor,
	randn_like: (input: Tensor, opts: TensorOptions?) -> Tensor,
	random_: (input: Tensor, from: number?, to: number?) -> Tensor,
	randperm: (n: number, dtype: DTypeSpec?) -> Tensor,
	range: (start: number, stop: number?, step: number?, dtype: DTypeSpec?) -> Tensor,
	ravel: (input: Tensor) -> Tensor,
	real: (input: Tensor) -> Tensor,
	reciprocal: (input: Tensor) -> Tensor,
	relu: (input: Tensor) -> Tensor,
	remainder: (a: Tensor | number, b: Tensor | number) -> Tensor,
	["repeat"]: (input: Tensor, ...SizeArg) -> Tensor,
	repeat_interleave: (input: Tensor, repeats: Tensor | number | {number}, dim: number?) -> Tensor,
	reshape: (input: Tensor, ...ShapeArg) -> Tensor,
	result_type: (...DTypeOperand) -> DType,
	rfft: (input: Tensor, n: number?, dim: number?, norm: string?, onesided: boolean?) -> ComplexTensor,
	rfft2: (input: Tensor, s: number | Shape?, dim: DimArg?, norm: string?) -> ComplexTensor,
	rfftfreq: (n: number, d: number?, dtype: DTypeSpec?) -> Tensor,
	rfftn: (input: Tensor, s: number | Shape?, dims: DimArg?, norm: string?) -> ComplexTensor,
	rms_norm: (input: Tensor, normalized_shape: Shape, weight: Tensor?, eps: number?) -> Tensor,
	roll: (input: Tensor, shifts: DimArg, dims: DimArg?) -> Tensor,
	rot90: (input: Tensor, k: number?, dims: DimArg?) -> Tensor,
	round: (input: Tensor, ndigits: number?, mode: RoundMode?) -> Tensor,
	row_stack: (tensors: {Tensor}) -> Tensor,
	rrelu: (input: Tensor, lower: number?, upper: number?, training: boolean?) -> Tensor,
	rsqrt: (input: Tensor) -> Tensor,
	save: (obj: SerializedValue, path: string?) -> buffer?,
	scalar_tensor: (value: number | boolean | Tensor, opts: TensorOptions?) -> Tensor,
	scatter: (input: Tensor, dim: number, index: Tensor, srcOrValue: Tensor | number, reduce: string?) -> Tensor,
	scatter_add: (input: Tensor, dim: number, index: Tensor, src: Tensor) -> Tensor,
	searchsorted: (sortedSequence: Tensor, values: Tensor, right: boolean?) -> Tensor,
	select: (input: Tensor, dim: number, index: number) -> Tensor,
	selu: (input: Tensor) -> Tensor,
	set_default_dtype: (dtype: DTypeSpec) -> (),
	set_flush_denormal: (enabled: boolean) -> boolean,
	set_num_interop_threads: (n: number) -> (),
	set_num_threads: (n: number) -> (),
	set_printoptions: (opts: PrintOptions?) -> (),
	set_rng_state: (state: number) -> (),
	sigmoid: (input: Tensor) -> Tensor,
	sign: (input: Tensor) -> Tensor,
	signbit: (input: Tensor) -> Tensor,
	sin: (input: Tensor) -> Tensor,
	sinc: (input: Tensor) -> Tensor,
	sinh: (input: Tensor) -> Tensor,
	slogdet: (A: Tensor) -> (Tensor, Tensor),
	softmax: (input: Tensor, dim: number?, dtype: DTypeSpec?) -> Tensor,
	softplus: (x: Tensor, beta: number?, threshold: number?) -> Tensor,
	solve: (A: Tensor, B: Tensor, left: boolean?) -> Tensor,
	solve_ex: (A: Tensor, B: Tensor, left: boolean?, check_errors: boolean?) -> (Tensor, Tensor),
	sort: (input: Tensor, dim: number?, descending: boolean?) -> (Tensor, Tensor),
	split: (input: Tensor, split_size_or_sections: number | {number}, dim: number?) -> {Tensor},
	sqrt: (input: Tensor) -> Tensor,
	square: (input: Tensor) -> Tensor,
	squeeze: (input: Tensor, dim: number?) -> Tensor,
	std: (input: Tensor, dim: number?, unbiased: boolean?, keepdim: boolean?) -> Tensor,
	stft: (input: Tensor, n_fft: number, hop_length: number?, win_length: number?, window: Tensor | {number}?, center: boolean?, pad_mode: string?, normalized: boolean?, onesided: boolean?, return_complex: boolean?) -> ComplexTensor,
	sub: (input: Tensor, other: TensorOrNumber, alpha: number?) -> Tensor,
	sum: (input: Tensor, dim: number?, keepdim: boolean?, dtype: DTypeSpec?) -> Tensor,
	svd: (A: Tensor, full_matrices: boolean?) -> (Tensor, Tensor, Tensor),
	svdvals: (A: Tensor) -> Tensor,
	swapaxes: (input: Tensor, dim0: number, dim1: number) -> Tensor,
	swapdims: (input: Tensor, dim0: number, dim1: number) -> Tensor,
	t: (input: Tensor) -> Tensor,
	take: (input: Tensor, index: Tensor) -> Tensor,
	take_along_dim: (input: Tensor, indices: Tensor, dim: number?) -> Tensor,
	tan: (input: Tensor) -> Tensor,
	tanh: (input: Tensor) -> Tensor,
	tensor_split: (input: Tensor, indices_or_sections: number | {number}, dim: number?) -> {Tensor},
	tensordot: (a: Tensor, b: Tensor, dims: number | {number} | {{number}}?, out_dims: DimArg?) -> Tensor,
	tensorinv: (A: Tensor, ind: number?) -> Tensor,
	tensorsolve: (A: Tensor, B: Tensor, dims: DimArg?) -> Tensor,
	tile: (input: Tensor, ...SizeArg) -> Tensor,
	topk: (input: Tensor, k: number, dim: number?, largest: boolean?, sorted: boolean?) -> (Tensor, Tensor),
	trace: (input: Tensor) -> Tensor,
	transpose: (input: Tensor, dim0: number, dim1: number) -> Tensor,
	trapezoid: (input: Tensor, x: Tensor?, dx: number?, dim: number?) -> Tensor,
	trapz: (input: Tensor, x: Tensor?, dx: number?, dim: number?) -> Tensor,
	triangular_solve: (B: Tensor, A: Tensor, upper: boolean?, transpose: boolean?, unitriangular: boolean?) -> (Tensor, Tensor),
	tril: (input: Tensor, diagonal: number?) -> Tensor,
	triplet_margin_loss: (anchor: Tensor, positive: Tensor, negative: Tensor, margin: number?, p: number?) -> Tensor,
	triu: (input: Tensor, diagonal: number?) -> Tensor,
	true_divide: (input: Tensor, other: TensorOrNumber) -> Tensor,
	trunc: (input: Tensor) -> Tensor,
	unbind: (input: Tensor, dim: number?) -> {Tensor},
	unflatten: (input: Tensor, dim: number, sizes: number | Shape) -> Tensor,
	uniform: (...FactoryArg) -> Tensor,
	unique: (input: Tensor, sorted: boolean | UniqueOptions?, return_inverse: boolean?, return_counts: boolean?, dim: number?) -> (Tensor, Tensor?, Tensor?),
	unique_consecutive: (input: Tensor, return_inverse: boolean?, return_counts: boolean?, dim: number?) -> (Tensor, Tensor?, Tensor?),
	unsqueeze: (input: Tensor, dim: number) -> Tensor,
	use_deterministic_algorithms: (flag: boolean, warn_only: boolean?) -> (),
	vander: (x: Tensor, N: number?, increasing: boolean?) -> Tensor,
	var: (input: Tensor, dim: number?, unbiased: boolean?, keepdim: boolean?) -> Tensor,
	vdot: (input: Tensor, other: Tensor) -> Tensor,
	vecdot: (x: Tensor, y: Tensor, dim: number?) -> Tensor,
	vector_norm: (x: Tensor, ord: number | string?, dim: DimArg?, keepdim: boolean?) -> Tensor,
	view: (input: Tensor, ...ShapeArg) -> Tensor,
	view_as_complex: (input: Tensor) -> ComplexTensor,
	view_as_real: (input: ComplexTensor) -> Tensor,
	vsplit: (input: Tensor, sections: number | {number}) -> {Tensor},
	vstack: (tensors: {Tensor}) -> Tensor,
	where: (condition: Tensor, input: TensorOrNumber?, other: TensorOrNumber?) -> Tensor,
	xlog1py: (x: Tensor, y: Tensor) -> Tensor,
	xlogy: (x: Tensor, y: Tensor) -> Tensor,
	zeros_like: (input: Tensor, opts: TensorOptions?) -> Tensor,
	zeta: (input: Tensor) -> Tensor,
}

-- Custom kernel shapes: one shape shared by every output, one shape per output,
-- or a function that receives the input shapes and returns a shape or shape list.
export type KernelShapeSpec = Shape | {Shape} | ((inputShapes: {Shape}) -> Shape | {Shape})

-- The plain-number view passed to a custom kernel's forward and backward.
-- Numbers are keyed 0 .. numel-1. In backward, ctx.input(nInputs + 1) is the
-- current output's gradient, ctx.output(i) is the writable table for forward
-- input i's gradient, and ctx.outputIndex names the output whose gradient is
-- being processed. backward returns one table per forward input.
export type KernelNumericContext = {
	input: (index: number) -> KernelNumberTable,
	output: (index: number) -> KernelNumberTable,
	start: number,
	finish: number,
	numel: number,
	shape: Shape,
	outputShapes: {Shape},
	inputShapes: {Shape},
	params: KernelParams,
	outputIndex: number?,
	outputCount: number?,
}

-- forward returns one plain-number table per output. The registered callable
-- returns one Tensor per table; MakeKernelCallable maps those types.
export type KernelForward = (ctx: KernelNumericContext) -> ...KernelNumberTable

-- backward returns one plain-number table per forward input (its gradient
-- contribution for this output). ctx.output(i) can supply the writable table
-- for input i, just as forward uses ctx.output(i). Inputs without grad still
-- return a table; the runtime ignores those entries.
export type KernelBackward = (ctx: KernelNumericContext) -> ...KernelNumberTable

-- Legacy name for KernelBackward.
export type KernelFunction = KernelBackward

-- Optional fields (outputs, dtype, shape, params, backward) are accepted by an
-- indexer instead of optional fields: Luau 0.751 fails to infer a type pack
-- through a generic table with optional fields. Runtime validation checks each
-- optional field by key. The shared callback parameter gives both backward
-- (ctx) and shape (inputShapes) lambdas a useful contextual type under the
-- indexer union.
type KernelCallbackArg = KernelNumericContext & {[number]: Shape}
type KernelBackwardFunction = (ctx: KernelCallbackArg) -> ...KernelNumberTable
type KernelShapeFunction = (inputShapes: KernelCallbackArg) -> Shape | {Shape}

export type KernelOption =
	number
	| string
	| DType
	| Shape
	| {Shape}
	| KernelParams
	| KernelBackwardFunction
	| KernelShapeFunction

export type KernelSpec<O...> = {
	name: string,
	inputs: number,
	forward: (ctx: KernelNumericContext) -> O...,
	[string]: KernelOption | ((arg: KernelCallbackArg) -> O...),
}

-- Maps every forward return type directly to Tensor (no intermediate alias, so
-- hovers and errors show plain Tensor). Luau 0.751 cannot serialize a free
-- return pack from inferred multiple returns (luau issue #2088): when that
-- happens the callable falls back to variadic ...Tensor, so destructuring still
-- gives Tensors. Annotating forward's return types, for example
-- (KernelNumberTable, KernelNumberTable), gives the exact (Tensor, Tensor).
type KernelCallableBase = (Tensor, ...(Tensor | KernelParams)) -> ()
type VariadicKernelCallable = (Tensor, ...(Tensor | KernelParams)) -> ...Tensor
type function MakeKernelCallable(forward)
	local ok, returns = pcall(function() return forward:returns() end)
	if not ok then return VariadicKernelCallable end
	local head = returns.head
	local mapped = {}
	if head then
		for i = 1, #head do mapped[i] = Tensor end
	end
	local params = KernelCallableBase:parameters()
	return types.newfunction(params, { head = mapped })
end

export type KernelCallableOf<O...> = MakeKernelCallable<(KernelNumericContext) -> O...>

--////////////////////////////////////////////////////////////////////
-- CHECKPOINT / OPTIMIZER / SCHEDULER STATE
--////////////////////////////////////////////////////////////////////

-- A module's parameter and buffer snapshot: every value is a tensor.
export type StateDict = {[string]: Tensor}

-- Model architecture fields recorded by Checkpoint.save.
export type CheckpointConfig = {
	vocab_size: number?,
	block_size: number?,
	n_layer: number?,
	n_head: number?,
	n_embd: number?,
}

export type CheckpointModel = {
	state_dict: (self: CheckpointModel) -> StateDict,
	load_state_dict: (self: CheckpointModel, state: StateDict, strict: boolean?) -> (),
}

-- SGD saves a tensor velocity per parameter; Adam saves {m, v, max_v?, t} per parameter.
export type OptimizerStateEntry = Tensor | {m: Tensor, v: Tensor, max_v: Tensor?, t: number}

export type OptimizerState = {
	states: {[number]: OptimizerStateEntry},
	count: number,
	lr: number,
	momentum: number?,
	weight_decay: number?,
	betas: {number}?,
	eps: number?,
	decoupled: boolean?,
	nesterov: boolean?,
	amsgrad: boolean?,
	kind: string,
	strict: boolean?,
}

-- What load_state_dict accepts: a full saved OptimizerState or an older
-- partial snapshot whose only guaranteed field is states.
export type OptimizerStatePartial = {
	states: {[number]: OptimizerStateEntry},
	count: number?,
	lr: number?,
	momentum: number?,
	weight_decay: number?,
	betas: {number}?,
	eps: number?,
	decoupled: boolean?,
	nesterov: boolean?,
	amsgrad: boolean?,
	kind: string?,
	strict: boolean?,
}

export type OptimizerStateInput = OptimizerState | OptimizerStatePartial

export type SchedulerState = {
	last: number?,
	step_size: number?,
	gamma: number?,
	base: number?,
	T_max: number?,
	eta_min: number?,
	warmup_steps: number?,
	patience: number?,
	factor: number?,
	best: number?,
	bad: number?,
	lr: number?,
	format: number,
	strict: boolean?,
}

-- What load_state_dict accepts: a full saved SchedulerState or a legacy
-- partial snapshot with a subset of fields.
export type SchedulerStatePartial = {
	last: number?,
	step_size: number?,
	gamma: number?,
	base: number?,
	T_max: number?,
	eta_min: number?,
	warmup_steps: number?,
	patience: number?,
	factor: number?,
	best: number?,
	bad: number?,
	lr: number?,
	format: number?,
	strict: boolean?,
}

export type SchedulerStateInput = SchedulerState | SchedulerStatePartial

export type CheckpointState = {
	format: number,
	model: StateDict,
	opt: OptimizerState?,
	sched: SchedulerState?,
	config: CheckpointConfig?,
	copied: boolean,
}

export type SumContext = {
	index: number,
	indices: Indices,
	value: number,
	currentSum: number,
	tensor: Tensor,
}

--////////////////////////////////////////////////////////////////////
-- FLOW
--////////////////////////////////////////////////////////////////////

-- Operations are named freely: add/sub/mul/div/pow/neg have numeric
-- fallbacks, everything else (conj, dot, cross, normalize, ...) is custom.
export type FlowOperations<T> = {
	add: ((a: T, b: T) -> T)?,
	sub: ((a: T, b: T) -> T)?,
	mul: ((a: T, b: T) -> T)?,
	div: ((a: T, b: T) -> T)?,
	pow: ((a: T, e: number) -> T)?,
	neg: ((a: T) -> T)?,
	conj: ((a: T) -> T)?,
	normalize: ((a: T) -> T)?,
	dot: ((a: T, b: T) -> number)?,
	cross: ((a: T, b: T) -> T)?,
}
-- autograd[op] = function(g, a, b) -> ga, gb, with g an element of the
-- output. backwardAdd is the legacy name for the add rule.
export type FlowAutograd<T> = {
	backwardAdd: ((grad: T, a: T, b: T, result: T) -> (T, T))?,
	add: ((grad: T, a: T, b: T) -> (T, T))?,
	sub: ((grad: T, a: T, b: T) -> (T, T))?,
	mul: ((grad: T, a: T, b: T) -> (T, T))?,
	div: ((grad: T, a: T, b: T) -> (T, T))?,
	pow: ((grad: T, a: T, b: T) -> (T, T))?,
	neg: ((grad: T, a: T) -> T)?,
}
export type FlowConfig<T> = {
	elementConstructor: (num: number) -> T,
	elementToNumber: (obj: T) -> number,
	defaultValue: (() -> T)?,
	zero: T?,
	one: T?,
	differentiable: boolean?,
	metamethodAttempt: boolean?,
	operations: FlowOperations<T>?,
	autograd: FlowAutograd<T>?,
}
export type FlowTensor<T> = typeof(setmetatable(
	{} :: {
		shape: Shape,
		strides: Strides,
		numel: number,
		ndim: number,
		dtype: DType,
		device: Device,
		offset: number,
		requires_grad: boolean,
		grad: FlowTensor<T>?,
		elements: {T},
		tensor: Tensor,
		parents: {FlowTensor<T>},
		_op: string,
		_kind: string,
	},
	{} :: {
		__index: FlowTensorMethods<T>,
		__add: (a: FlowTensor<T>, b: FlowTensor<T> | number) -> FlowTensor<T>,
		__sub: (a: FlowTensor<T>, b: FlowTensor<T> | number) -> FlowTensor<T>,
		__mul: (a: FlowTensor<T>, b: FlowTensor<T> | number) -> FlowTensor<T>,
		__div: (a: FlowTensor<T>, b: FlowTensor<T> | number) -> FlowTensor<T>,
		__unm: (a: FlowTensor<T>) -> FlowTensor<T>,
		__pow: (a: FlowTensor<T>, b: number) -> FlowTensor<T>,
		__len: (a: FlowTensor<T>) -> number,
		__tostring: (a: FlowTensor<T>) -> string,
	}))
export type FlowTensorMethods<T> = {
	add: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor | number) -> FlowTensor<T>,
	sub: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor | number) -> FlowTensor<T>,
	mul: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor | number) -> FlowTensor<T>,
	div: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor | number) -> FlowTensor<T>,
	neg: (self: FlowTensor<T>) -> FlowTensor<T>,
	pow: (self: FlowTensor<T>, exponent: number) -> FlowTensor<T>,
	matmul: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor) -> FlowTensor<T>,
	add_: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor | number) -> FlowTensor<T>,
	sub_: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor | number) -> FlowTensor<T>,
	mul_: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor | number) -> FlowTensor<T>,
	div_: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor | number) -> FlowTensor<T>,
	sum: (self: FlowTensor<T>) -> FlowTensor<T>,
	mean: (self: FlowTensor<T>) -> FlowTensor<T>,
	max: (self: FlowTensor<T>, dim: number?, keepdim: boolean?) -> FlowTensor<T>,
	min: (self: FlowTensor<T>, dim: number?, keepdim: boolean?) -> FlowTensor<T>,
	prod: (self: FlowTensor<T>, dim: number?, keepdim: boolean?) -> FlowTensor<T>,
	var: (self: FlowTensor<T>, dim: number?, keepdim: boolean?, unbiased: boolean?) -> FlowTensor<T>,
	std: (self: FlowTensor<T>, dim: number?, keepdim: boolean?, unbiased: boolean?) -> FlowTensor<T>,
	norm: (self: FlowTensor<T>, p: number?, dim: number?, keepdim: boolean?) -> FlowTensor<T>,
	cumsum: (self: FlowTensor<T>, dim: number) -> FlowTensor<T>,
	argmax: (self: FlowTensor<T>, dim: number?, keepdim: boolean?) -> FlowTensor<T>,
	argmin: (self: FlowTensor<T>, dim: number?, keepdim: boolean?) -> FlowTensor<T>,
	dot: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor) -> FlowTensor<T>,
	mv: (self: FlowTensor<T>, vec: FlowTensor<T> | Tensor) -> FlowTensor<T>,
	outer: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor) -> FlowTensor<T>,
	bmm: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor) -> FlowTensor<T>,
	addmm: (self: FlowTensor<T>, mat1: FlowTensor<T> | Tensor, mat2: FlowTensor<T> | Tensor, alpha: number?, beta: number?) -> FlowTensor<T>,
	hadamard: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor) -> FlowTensor<T>,
	kron: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor) -> FlowTensor<T>,
	diag: (self: FlowTensor<T>, offset: number?) -> FlowTensor<T>,
	triu: (self: FlowTensor<T>, k: number?) -> FlowTensor<T>,
	tril: (self: FlowTensor<T>, k: number?) -> FlowTensor<T>,
	frobenius: (self: FlowTensor<T>) -> FlowTensor<T>,
	cross: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor, dim: number?) -> FlowTensor<T>,
	trace: (self: FlowTensor<T>) -> FlowTensor<T>,
	sum_expr: (self: FlowTensor<T>, dim: Indices?, fn: (ctx: SumContext) -> number) -> FlowTensor<T>,
	eq: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor | number) -> FlowTensor<T>,
	ne: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor | number) -> FlowTensor<T>,
	lt: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor | number) -> FlowTensor<T>,
	le: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor | number) -> FlowTensor<T>,
	gt: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor | number) -> FlowTensor<T>,
	ge: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor | number) -> FlowTensor<T>,
	all: (self: FlowTensor<T>, dim: number?, keepdim: boolean?) -> FlowTensor<T>,
	any: (self: FlowTensor<T>, dim: number?, keepdim: boolean?) -> FlowTensor<T>,
	where: (self: FlowTensor<T>, condition: FlowTensor<T> | Tensor, y: FlowTensor<T> | Tensor) -> FlowTensor<T>,
	index_select: (self: FlowTensor<T>, dim: number, indices: FlowTensor<T> | Tensor) -> FlowTensor<T>,
	gather: (self: FlowTensor<T>, dim: number, index: FlowTensor<T> | Tensor) -> FlowTensor<T>,
	masked_fill: (self: FlowTensor<T>, mask: FlowTensor<T> | Tensor, value: number) -> FlowTensor<T>,
	masked_select: (self: FlowTensor<T>, mask: FlowTensor<T> | Tensor) -> FlowTensor<T>,
	isclose: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor, rtol: number?, atol: number?) -> FlowTensor<T>,
	allclose: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor, rtol: number?, atol: number?) -> boolean,
	isnan: (self: FlowTensor<T>) -> FlowTensor<T>,
	isinf: (self: FlowTensor<T>) -> FlowTensor<T>,
	isfinite: (self: FlowTensor<T>) -> FlowTensor<T>,
	cdist: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor, p_norm: number?) -> FlowTensor<T>,
	reshape: (self: FlowTensor<T>, shape: Shape) -> FlowTensor<T>,
	view: (self: FlowTensor<T>, shape: Shape) -> FlowTensor<T>,
	flatten: (self: FlowTensor<T>, startDim: number?, endDim: number?) -> FlowTensor<T>,
	transpose: (self: FlowTensor<T>, dim0: number, dim1: number) -> FlowTensor<T>,
	permute: (self: FlowTensor<T>, order: Indices) -> FlowTensor<T>,
	squeeze: (self: FlowTensor<T>, dim: number?) -> FlowTensor<T>,
	unsqueeze: (self: FlowTensor<T>, dim: number) -> FlowTensor<T>,
	expand: (self: FlowTensor<T>, shape: Shape) -> FlowTensor<T>,
	repeat_tensor: (self: FlowTensor<T>, repeats: Indices) -> FlowTensor<T>,
	narrow: (self: FlowTensor<T>, dim: number, start: number, length: number) -> FlowTensor<T>,
	select: (self: FlowTensor<T>, dim: number, index: number) -> FlowTensor<T>,
	chunk: (self: FlowTensor<T>, chunks: number, dim: number) -> {FlowTensor<T>},
	split: (self: FlowTensor<T>, size: number, dim: number) -> {FlowTensor<T>},
	cat: (self: FlowTensor<T>, others: {FlowTensor<T> | Tensor}, dim: number) -> FlowTensor<T>,
	stack: (self: FlowTensor<T>, others: {FlowTensor<T> | Tensor}, dim: number) -> FlowTensor<T>,
	t: (self: FlowTensor<T>) -> FlowTensor<T>,
	map: (self: FlowTensor<T>, fn: UnaryOp) -> FlowTensor<T>,
	map2: (self: FlowTensor<T>, other: FlowTensor<T> | Tensor, fn: BinaryOp) -> FlowTensor<T>,
	clone: (self: FlowTensor<T>) -> FlowTensor<T>,
	copy_: (self: FlowTensor<T>, src: FlowTensor<T> | Tensor) -> FlowTensor<T>,
	get: (self: FlowTensor<T>, indices: Indices) -> T,
	set_: (self: FlowTensor<T>, indices: Indices, value: T | number) -> (),
	fill_: (self: FlowTensor<T>, value: T | number) -> FlowTensor<T>,
	zero_: (self: FlowTensor<T>) -> FlowTensor<T>,
	to_table: (self: FlowTensor<T>) -> {number},
	to_buffer: (self: FlowTensor<T>) -> buffer,
	toString: (self: FlowTensor<T>, precision: number?) -> string,
	nbytes: (self: FlowTensor<T>) -> number,
	logical_bytes: (self: FlowTensor<T>) -> number,
	byteCount: (self: FlowTensor<T>) -> number,
	getByteCount: (self: FlowTensor<T>) -> number,
	byteSize: (self: FlowTensor<T>) -> number,
	elementSize: (self: FlowTensor<T>) -> number,
	size: (self: FlowTensor<T>, dim: number?) -> number,
	is_same_shape: (self: FlowTensor<T>, other: FlowTensor<T>) -> boolean,
	is_contiguous: (self: FlowTensor<T>) -> boolean,
	contiguous: (self: FlowTensor<T>) -> FlowTensor<T>,
	requires_grad_: (self: FlowTensor<T>, flag: boolean) -> FlowTensor<T>,
	zero_grad: (self: FlowTensor<T>) -> (),
	retain_grad: (self: FlowTensor<T>) -> FlowTensor<T>,
	backward: (self: FlowTensor<T>, incoming: Tensor?) -> (),
	at: (self: FlowTensor<T>, index: number) -> T,
	item: (self: FlowTensor<T>) -> T,
}
export type FlowInput<T> = number | T | Tensor | FlowTensor<T> | {FlowInput<T>}
export type FlowInstance<T> = {
	name: string,
	config: FlowConfig<T>,
	resolveOp: (self: FlowInstance<T>, opName: string, a: T | number, b: (T | number)?) -> T | FlowTensor<T>,
	zeros: (self: FlowInstance<T>, shape: Shape, requires_grad: boolean?) -> FlowTensor<T>,
	ones: (self: FlowInstance<T>, shape: Shape, requires_grad: boolean?) -> FlowTensor<T>,
	full: (self: FlowInstance<T>, shape: Shape, value: T | number, requires_grad: boolean?) -> FlowTensor<T>,
	tensor: (self: FlowInstance<T>, t: Tensor) -> FlowTensor<T>,
	wrap: (self: FlowInstance<T>, elements: {T}, shape: Shape) -> FlowTensor<T>,
	new: (self: FlowInstance<T>, data: FlowInput<T>, shape: Shape?, requires_grad: boolean?) -> FlowTensor<T>,
}

export type BitRangeResult = {
	min: number,
	max: number,
	bits: number,
	signed: boolean,
	isFloat: boolean,
	isInteger: boolean,
	isBoolean: boolean,
	label: string,
	smallestPositive: number?,
	epsilon: number?,
}

return Types