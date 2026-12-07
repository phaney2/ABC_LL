function [S, f, name] = abc_datafile(kind, tag, nlayers, suffix)
%ABC_DATAFILE  Load a generated .mat, checking it is the stack you asked for.
%
%   S              = ABC_DATAFILE(kind, tag, nlayers)
%   [S, f, name]   = ABC_DATAFILE(kind, tag, nlayers, suffix)
%
%   Returns the loaded struct, and optionally its full path and bare name
%   for messages and titles.
%
%   kind     'levels' | 'dosmap' | 'zerofield' | 'semiclassical'
%   tag      canonical model name, e.g. 'full', 'full_minimal',
%            'two_band_minimal'
%   nlayers  number of graphene layers in the stack
%   suffix   optional extra, e.g. '_g1meV' or '_s3.5'
%
%   The filename convention is  <kind>_<tag>_<N>L<suffix>.mat  and it is
%   built in exactly one other place, `abc_ll/matio.py::data_name`.  Change
%   both together.
%
%   The layer count is in the filename *and* inside the file, and this
%   checks they agree.  That is not paranoia: nearly everything downstream
%   -- the size of layer_weight, which index is the top layer, where the
%   Landau fan gaps fall -- is driven by the layer count, and every one of
%   those fails silently rather than loudly if it is wrong.  A six-layer
%   file read as a trilayer gives a plot that looks entirely reasonable and
%   is entirely wrong.

if nargin < 4, suffix = ''; end

here = fileparts(mfilename('fullpath'));
name = sprintf('%s_%s_%dL%s.mat', kind, tag, nlayers, suffix);
f    = fullfile(here, '..', 'data', name);

if ~isfile(f)
    error('abc:nodata', ['%s not found.\n' ...
        'Generate it with:\n' ...
        '    python3 scripts/export_%s.py %s %d'], ...
        name, kindscript(kind), tag, nlayers);
end

S = load(f);

if ~isfield(S, 'n_layers')
    error('abc:nolayers', ['%s predates the layer count being a free ' ...
        'parameter and carries no n_layers field. Regenerate it.'], name);
end
if double(S.n_layers) ~= nlayers
    error('abc:layermismatch', ...
        '%s is named %d-layer but contains n_layers = %d.', ...
        name, nlayers, double(S.n_layers));
end
end

% ----------------------------------------------------------------------
function s = kindscript(kind)
switch kind
    case {'levels', 'dosmap'}, s = 'for_matlab';
    case 'zerofield',          s = 'zerofield';
    case 'semiclassical',      s = 'semiclassical';
    otherwise,                 s = kind;
end
end
