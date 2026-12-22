-- Minimal Roblox-like module loader for Lune tests.
-- It maps src/ to a virtual Instance tree so that Roblox-style
-- `require(script.Parent.X)` calls work unchanged.
local fs = require("@lune/fs")
local process = require("@lune/process")

local Harness = {}
Harness.root = if type(process.cwd) == "function" then process.cwd() else process.cwd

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
	return setmetatable(node, mt)
end

local function build(srcDir)
	local root = newNode("src", "Folder", nil)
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
	local env = setmetatable({
		script = node,
		require = function(target)
			if type(target) ~= "table" or not target._modulePath then
				error("bad require target: " .. tostring(target), 2)
			end
			return loadModule(target)
		end,
	}, { __index = getfenv(chunk) })
	setfenv(chunk, env)
	local ok, result = pcall(chunk)
	loading[node] = nil
	if not ok then
		error("runtime error in " .. node._modulePath .. ": " .. tostring(result))
	end
	cache[node] = result
	return result
end

Harness.tree = build(joinPath(Harness.root, "src"))
Harness.LoadMain = function()
	return loadModule(Harness.tree)
end
Harness.loadFile = function(relPath)
	local node = Harness.tree
	for _, part in ipairs(string.split(relPath, "/")) do
		node = node and node._children[part]
	end
	assert(node, "module not found: " .. relPath)
	return loadModule(node)
end

-- Simple test recorder -------------------------------------------------------
local Suite = {}
Suite.__index = Suite

function Harness.suite(name)
	return setmetatable({ name = name, passed = 0, failed = 0, failures = {} }, Suite)
end

function Suite:fail(msg)
	self.failed += 1
	if #self.failures < 20 then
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
	self:fail(
		string.format(
			"%s: expected %s, got %s",
			label or "eq",
			tostring(expected),
			tostring(actual)
		)
	)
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
	for _, f in ipairs(self.failures) do
		print("  FAIL: " .. f)
	end
	return self.failed == 0
end

function Harness.deepEqual(a, b, seen)
	if a == b then
		return true
	end
	if type(a) ~= type(b) or type(a) ~= "table" then
		return false, string.format("%s ~= %s", tostring(a), tostring(b))
	end
	for k, v in pairs(a) do
		if k ~= "__cycle" then
			local ok, msg = Harness.deepEqual(v, b[k])
			if not ok then
				return false, string.format("[%s] %s", tostring(k), msg)
			end
		end
	end
	for k in pairs(b) do
		if a[k] == nil then
			return false, string.format("missing key %s", tostring(k))
		end
	end
	return true
end

return Harness
