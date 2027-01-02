-- Roblox-like module loader and test harness for LewaHTTP Lune tests.
local fs = require("@lune/fs")
local process = require("@lune/process")
local serde = require("@lune/serde")
local taskLib = require("@lune/task")

-- Roblox contains errors raised in task.spawn and task.defer threads; Lune does
-- not, so wrap callbacks to match Roblox and keep the test exit status clean.
local moduleTask = table.clone(taskLib)
local function resumeThread(tag, thread, args)
	local ok, err = coroutine.resume(thread, table.unpack(args, 1, args.n))
	if not ok then
		print(tag .. " " .. tostring(err))
	end
end
function moduleTask.spawn(callback, ...)
	local args = table.pack(...)
	if type(callback) == "thread" then
		return taskLib.spawn(resumeThread, "[task.spawn]", callback, args)
	end
	return taskLib.spawn(function()
		local ok, err = pcall(callback, table.unpack(args, 1, args.n))
		if not ok then
			print("[task.spawn] " .. tostring(err))
		end
	end)
end
function moduleTask.defer(callback, ...)
	local args = table.pack(...)
	if type(callback) == "thread" then
		return taskLib.defer(resumeThread, "[task.defer]", callback, args)
	end
	return taskLib.defer(function()
		local ok, err = pcall(callback, table.unpack(args, 1, args.n))
		if not ok then
			print("[task.defer] " .. tostring(err))
		end
	end)
end

local Harness = {}
Harness.root = if type(process.cwd) == "function" then process.cwd() else process.cwd
Harness.task = taskLib

local function joinPath(a, b)
	if a:sub(-1) == "/" then
		return a .. b
	end
	return a .. "/" .. b
end

local function readTree(dirPath, files)
	for _, entry in ipairs(fs.readDir(dirPath)) do
		local full = joinPath(dirPath, entry)
		if fs.isDir(full) then
			readTree(full, files)
		elseif entry:sub(-5) == ".luau" then
			files[#files + 1] = full
		end
	end
end

local function newNode(name, className, parent)
	local node = {
		Name = name,
		ClassName = className,
		Parent = parent,
		_children = {},
		_list = {},
	}
	local mt = {
		__index = function(self, key)
			return self._children[key]
		end,
	}
	function node.GetAttribute(_self, _name)
		return nil
	end
	return setmetatable(node, mt)
end

local function build(srcDir)
	local root = newNode("LewaHTTP", "Folder", nil)
	root._modulePath = nil
	local files = {}
	readTree(srcDir, files)
	for _, full in ipairs(files) do
		local rel = full:sub(#srcDir + 2)
		local parts = string.split(rel, "/")
		local node = root
		for i = 1, #parts do
			local part = parts[i]
			local isLast = i == #parts
			if isLast then
				local name = part:sub(1, -6)
				if name == "init" then
					node._modulePath = full
				else
					local child = newNode(name, "ModuleScript", node)
					child._modulePath = full
					node._children[name] = child
					node._list[#node._list + 1] = child
				end
			else
				local child = node._children[part]
				if not child then
					child = newNode(part, "Folder", node)
					node._children[part] = child
					node._list[#node._list + 1] = child
				end
				node = child
			end
		end
	end
	return root
end

-- Fake Secret type support -----------------------------------------------------
local realTypeof = typeof
local fakeSecrets = {}
local function shimTypeof(value)
	if fakeSecrets[value] then
		return "Secret"
	end
	return realTypeof(value)
end

function Harness.fakeSecret()
	local value = newproxy(true)
	fakeSecrets[value] = true
	return value
end

-- Scriptable HttpService shim --------------------------------------------------
local function escapeJson(text)
	local escaped = string.gsub(text, "\\", "\\\\")
	escaped = string.gsub(escaped, '"', '\\"')
	escaped = string.gsub(escaped, "\n", "\\n")
	escaped = string.gsub(escaped, "\r", "\\r")
	escaped = string.gsub(escaped, "\t", "\\t")
	return escaped
end

local function encodeJson(value)
	local valueType = type(value)
	if value == nil then
		return "null"
	elseif valueType == "boolean" then
		return if value then "true" else "false"
	elseif valueType == "number" then
		if value ~= value or value == math.huge or value == -math.huge then
			error("cannot encode non-finite number")
		end
		return tostring(value)
	elseif valueType == "string" then
		return '"' .. escapeJson(value) .. '"'
	elseif valueType == "table" then
		local count = 0
		local maxIndex = 0
		local isArray = true
		for key in pairs(value) do
			count += 1
			if type(key) == "number" and key >= 1 and key % 1 == 0 then
				if key > maxIndex then
					maxIndex = key
				end
			else
				isArray = false
			end
		end
		if count == 0 then
			return "[]"
		end
		if isArray and maxIndex == count then
			local parts = table.create(count)
			for i = 1, count do
				parts[i] = encodeJson(value[i])
			end
			return "[" .. table.concat(parts, ",") .. "]"
		end
		local keys = {}
		for key in pairs(value) do
			if type(key) ~= "string" then
				error("cannot encode table with mixed keys")
			end
			keys[#keys + 1] = key
		end
		table.sort(keys)
		local parts = table.create(#keys)
		for i = 1, #keys do
			local key = keys[i]
			parts[i] = '"' .. escapeJson(key) .. '":' .. encodeJson(value[key])
		end
		return "{" .. table.concat(parts, ",") .. "}"
	end
	error("cannot encode " .. valueType)
end

local guidCounter = 0
local HttpService = {
	lastRequest = nil,
	nextReply = nil,
}
function HttpService:JSONEncode(value)
	return encodeJson(value)
end
function HttpService:JSONDecode(text)
	return serde.decode("json", text)
end
function HttpService:GenerateGUID(withBraces)
	guidCounter += 1
	local guid = string.format("00000000-0000-4000-8000-%012d", guidCounter)
	if withBraces then
		return "{" .. guid .. "}"
	end
	return guid
end
function HttpService:RequestAsync(request)
	self.lastRequest = request
	local reply = self.nextReply
	if reply == nil then
		error("HttpService:RequestAsync is not scripted", 0)
	end
	if type(reply) == "function" then
		return reply(request)
	end
	return reply
end
Harness.HttpService = HttpService

-- Fake RunService.Heartbeat for the bundled Promise module ---------------------
-- Runs only while a callback is connected, so Lune exits when tests finish.
local heartbeatConnections = {}
local heartbeatRunning = false
local Heartbeat = {}
function Heartbeat:Connect(callback)
	local connection = {
		Connected = true,
		Callback = callback,
	}
	function connection:Disconnect()
		self.Connected = false
	end
	table.insert(heartbeatConnections, connection)
	if not heartbeatRunning then
		heartbeatRunning = true
		taskLib.spawn(function()
			while heartbeatRunning do
				taskLib.wait(1 / 60)
				local anyConnected = false
				for _, item in ipairs(table.clone(heartbeatConnections)) do
					if item.Connected then
						anyConnected = true
						taskLib.spawn(item.Callback)
					end
				end
				if not anyConnected then
					table.clear(heartbeatConnections)
					heartbeatRunning = false
				end
			end
		end)
	end
	return connection
end
function Heartbeat:Wait()
	taskLib.wait()
end
local RunService = { Heartbeat = Heartbeat }

-- Virtual tree and module loader ----------------------------------------------
Harness.tree = build(joinPath(Harness.root, "src"))

local gameObject = {
	services = {
		HttpService = HttpService,
		RunService = RunService,
	},
}
function gameObject:GetService(name)
	local service = self.services[name]
	if service == nil then
		error("fake game has no service " .. tostring(name), 2)
	end
	return service
end
Harness.game = gameObject

local enumShim = {
	HttpCompression = table.freeze({
		None = table.freeze({ Name = "None" }),
		Gzip = table.freeze({ Name = "Gzip" }),
	}),
}

local cache = {}
local loading = {}

local function loadModule(node)
	if cache[node] ~= nil then
		return cache[node]
	end
	assert(node._modulePath, "not a module: " .. tostring(node and node.Name))
	assert(not loading[node], "require cycle at " .. node._modulePath)
	loading[node] = true
	local source = fs.readFile(node._modulePath)
	local chunk, err = loadstring(source, "@" .. node._modulePath)
	if not chunk then
		loading[node] = nil
		error("load error in " .. node._modulePath .. ": " .. tostring(err))
	end
	local baseEnv = getfenv(chunk)
	local env = setmetatable({
		script = node,
		require = function(target)
			if type(target) ~= "table" or not target._modulePath then
				error("bad require target: " .. tostring(target), 2)
			end
			return loadModule(target)
		end,
		task = moduleTask,
		game = gameObject,
		typeof = shimTypeof,
		Enum = enumShim,
	}, { __index = baseEnv })
	setfenv(chunk, env)
	local ok, result = pcall(chunk)
	loading[node] = nil
	if not ok then
		error("runtime error in " .. node._modulePath .. ": " .. tostring(result))
	end
	cache[node] = result
	return result
end

Harness.LoadMain = function()
	local main = loadModule(Harness.tree)
	-- Use the bundled Promise module's own switch to mute unhandled-rejection
	-- warnings that the tests trigger on purpose.
	local promise = Harness.loadFile("Promise")
	if type(promise) == "table" then
		promise.TEST = true
	end
	return main
end
Harness.loadFile = function(relPath)
	local node = Harness.tree
	for _, part in ipairs(string.split(relPath, "/")) do
		node = node and node._children[part]
	end
	assert(node, "module not found: " .. relPath)
	return loadModule(node)
end

-- Runs fn in a Lune task coroutine, so yielding APIs can be tested from a script.
function Harness.await(fn)
	local done = false
	local packed
	taskLib.spawn(function()
		packed = table.pack(pcall(fn))
		done = true
	end)
	while not done do
		taskLib.wait()
	end
	if not packed[1] then
		error(packed[2], 0)
	end
	return table.unpack(packed, 2, packed.n)
end

function Harness.waitFor(predicate, timeoutSeconds)
	local deadline = os.clock() + (timeoutSeconds or 5)
	while not predicate() do
		if os.clock() > deadline then
			return false
		end
		taskLib.wait()
	end
	return true
end

-- Simple test recorder ---------------------------------------------------------
local Suite = {}
Suite.__index = Suite

function Harness.suite(name)
	return setmetatable({ name = name, passed = 0, failed = 0, failures = {} }, Suite)
end

function Suite:fail(msg)
	self.failed += 1
	if #self.failures < 40 then
		table.insert(self.failures, msg)
	end
end

function Suite:check(cond, label)
	if cond then
		self.passed += 1
	else
		self:fail(label or "check failed")
	end
	return cond
end

function Suite:eq(actual, expected, label)
	if actual == expected then
		self.passed += 1
		return true
	end
	self:fail(string.format("%s: expected %s, got %s", label or "eq", tostring(expected), tostring(actual)))
	return false
end

function Suite:deepEq(a, b, label)
	local ok, msg = Harness.deepEqual(a, b)
	if ok then
		self.passed += 1
		return true
	end
	self:fail(string.format("%s: %s", label or "deepEq", msg))
	return false
end

function Suite:throws(fn, label)
	local ok = pcall(fn)
	if not ok then
		self.passed += 1
		return true
	end
	self:fail((label or "throws") .. ": did not throw")
	return false
end

function Suite:report()
	local total = self.passed + self.failed
	print(string.format("[%s] %d checks, %d passed, %d failed", self.name, total, self.passed, self.failed))
	for _, failure in ipairs(self.failures) do
		print("  FAIL: " .. failure)
	end
	return self.failed == 0
end

function Harness.deepEqual(a, b)
	if a == b then
		return true
	end
	if type(a) ~= type(b) or type(a) ~= "table" then
		return false, string.format("%s ~= %s", tostring(a), tostring(b))
	end
	for key, value in pairs(a) do
		local ok, msg = Harness.deepEqual(value, b[key])
		if not ok then
			return false, string.format("[%s] %s", tostring(key), msg)
		end
	end
	for key in pairs(b) do
		if a[key] == nil then
			return false, string.format("missing key %s", tostring(key))
		end
	end
	return true
end

return Harness
