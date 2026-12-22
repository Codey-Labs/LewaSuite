local Harness = require("./harness")
local Lexer = Harness.loadFile("Lexer")
local T = Harness.loadFile("Lexer/TokenKinds")

local suite = Harness.suite("lexer")

local function kindsOf(src)
	local tokens, comments, errors = Lexer.tokenize(src)
	local kinds = {}
	for _, tk in ipairs(tokens) do
		kinds[#kinds + 1] = T.Names[tk.kind]
	end
	return kinds, comments, errors, tokens
end

do
	local kinds, _, errors = kindsOf("local x = 1 + 2")
	suite:deepEq(kinds, { "Local", "Name", "Eq", "Number", "Plus", "Number", "Eof" }, "basic token kinds")
	suite:eq(#errors, 0, "no errors basic")
end

do
	local kinds, _, errors = kindsOf("if x <= 2 and y ~= 3 then return ... end")
	suite:deepEq(kinds, { "If", "Name", "Le", "Number", "And", "Name", "NotEq", "Number", "Then", "Return", "DotDotDot", "End", "Eof" }, "keywords and ops")
	suite:eq(#errors, 0, "no errors keywords")
end

do
	local kinds, _, errors = kindsOf("x += 1; y //= 2; s ..= 'a';")
	suite:deepEq(kinds, { "Name", "PlusEq", "Number", "Semicolon", "Name", "DoubleSlashEq", "Number", "Semicolon", "Name", "DotDotEq", "String", "Semicolon", "Eof" }, "compound ops")
	suite:eq(#errors, 0, "no errors compound")
end

do
	local kinds, _, errors, tokens = kindsOf([[local s = "a\nb\x41\u{1F600}\z
   c"]])
	suite:eq(#errors, 0, "escapes no errors")
	suite:eq(tokens[4].value, "a\nbA\240\159\152\128c", "escapes decoded")
	suite:deepEq(kinds, { "Local", "Name", "Eq", "String", "Eof" }, "string kinds")
end

do
	local _, _, errors, tokens = kindsOf([===[local long = [==[hello
world]==]]===])
	suite:eq(#errors, 0, "long string no errors")
	suite:eq(tokens[4].value, "hello\nworld", "long string value")
end

do
	local kinds, comments, errors = kindsOf("-- hello\nlocal x = 1 -- tail\n--[==[ block ]==]\nreturn x")
	suite:eq(#errors, 0, "comments no errors")
	suite:eq(#comments, 3, "comment count")
	suite:eq(comments[1].text, " hello", "comment text")
	suite:eq(comments[3].text, " block ", "long comment text")
	suite:eq(comments[3].isLong, true, "long comment flag")
	suite:deepEq(kinds, { "Local", "Name", "Eq", "Number", "Return", "Name", "Eof" }, "comments kinds")
end

do
	local kinds, _, errors, tokens = kindsOf([[local n = 0x1F + 0b101 + 1_000 + 1.5e2 + .5]])
	suite:eq(#errors, 0, "numbers no errors")
	suite:eq(tokens[4].value, 31, "hex")
	suite:eq(tokens[6].value, 5, "binary")
	suite:eq(tokens[8].value, 1000, "underscore")
	suite:eq(tokens[10].value, 150, "exponent")
	suite:eq(tokens[12].value, 0.5, "leading dot")
	suite:deepEq(kinds, { "Local", "Name", "Eq", "Number", "Plus", "Number", "Plus", "Number", "Plus", "Number", "Plus", "Number", "Eof" }, "numbers kinds")
end

do
	local kinds, _, errors, tokens = kindsOf("local s = `hi {name}! {1 + 2}`")
	suite:eq(#errors, 0, "interp no errors")
	suite:deepEq(kinds, { "Local", "Name", "Eq", "InterpBegin", "Name", "InterpMid", "Number", "Plus", "Number", "InterpEnd", "Eof" }, "interp kinds")
	suite:eq(tokens[4].value, "hi ", "interp first chunk")
	suite:eq(tokens[6].value, "! ", "interp mid chunk")
	suite:eq(tokens[10].value, "", "interp end chunk")
end

do
	local kinds, _, errors, tokens = kindsOf("local t = `{`inner {x}`}`")
	suite:eq(#errors, 0, "nested interp no errors")
	suite:deepEq(kinds, { "Local", "Name", "Eq", "InterpBegin", "InterpBegin", "Name", "InterpEnd", "InterpEnd", "Eof" }, "nested interp kinds")
end

do
	local kinds, _, errors = kindsOf("local t = `no expr`")
	suite:eq(#errors, 0, "simple interp no errors")
	suite:deepEq(kinds, { "Local", "Name", "Eq", "InterpSimple", "Eof" }, "simple interp kinds")
end

do
	local _, _, errors = kindsOf("local s = 'abc")
	suite:eq(#errors, 1, "unterminated string error")
end

do
	local _, _, errors = kindsOf("local x = 1abc")
	suite:eq(#errors, 1, "malformed number error")
end

do
	local _, comments, errors = kindsOf("#!/usr/bin/env lua\nlocal x = 1")
	suite:check(#errors >= 1, "shebang is an error")
	suite:check(comments ~= nil, "comments returned")
end

-- Location check: 0-based line and column.
do
	local _, _, _, tokens = kindsOf("local x = 1\nreturn x")
	suite:eq(tokens[1].line, 0, "first token line")
	suite:eq(tokens[1].column, 0, "first token column")
	suite:eq(tokens[5].line, 1, "return token line")
	suite:eq(tokens[6].line, 1, "name token line")
	suite:eq(tokens[6].column, 7, "name token column")
	suite:eq(tokens[5].startIndex, 13, "return start index")
end

-- CRLF handling.
do
	local _, _, _, tokens = kindsOf("local x = 1\r\nreturn x")
	suite:eq(tokens[5].line, 1, "crlf line")
	suite:eq(tokens[6].column, 7, "crlf column")
end

assert(suite:report())
