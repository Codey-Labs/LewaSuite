--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Models.init  (aggregate)
--
-- Full-network constructors by domain, plus the cross-domain
-- pretrained weight registry.
--////////////////////////////////////////////////////////////////////

local Language = require(script.Parent.Language.init)
local Vision = require(script.Parent.Vision.init)
local Pretrained = require(script.Parent.Pretrained)
local Zoo = require(script.Parent.Zoo)
local ByteTokenizer = require(script.Parent.ByteTokenizer)

local Models = {
    Language = Language,
    Vision = Vision,
    Pretrained = Pretrained,
    Zoo = Zoo,
    ByteTokenizer = ByteTokenizer,
}

return Models
