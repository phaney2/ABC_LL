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
%   WHERE IT LOOKS.  The environment variable ABC_DATA, if set, is the data
%   directory; otherwise it falls back to the repository's own `data/`.
%   The Python exporters resolve the same variable in `scripts/_cli.py`, so
%   both halves of the pipeline read and write one tree.  Set it before
%   starting MATLAB, or from inside with setenv:
%
%       setenv('ABC_DATA', fullfile(getenv('WRK_DATA'), 'ABC_LL'))
%
%   Filenames already carry the layer count, so one directory holds every
%   stack.  To keep runs apart anyway, point ABC_DATA at a subdirectory.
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

repo = fileparts(here);          % not fullfile(here,'..'): that '..' ends up
                                 % in every path this function prints
root = getenv('ABC_DATA');
if isempty(root)
    root = fullfile(repo, 'data');
    whence = 'repository default; ABC_DATA is not set';
else
    whence = 'from ABC_DATA';
end
f = fullfile(root, name);

if ~isfile(f)
    % Name the directory as well as the file.  Once the location is an
    % environment variable, "not found" is at least as often the wrong
    % directory as a missing run, and the two need telling apart.
    %
    % The command below must be *runnable as printed*.  Absolute paths, no
    % placeholder for the interpreter: `python3` is not on PATH on this
    % machine and a shell shorthand like $PY is not a command either.  Both
    % have been pasted into a prompt and failed.
    py  = fullfile(repo, '.venv', 'Scripts', 'python.exe');
    cmd = sprintf('& "%s" scripts/export_%s.py %s %d', ...
                  py, kindscript(kind), tag, nlayers);
    % Only tell them to set ABC_DATA when it is actually set here -- the
    % exporter's own fallback is the same directory, so echoing it back
    % when it is unset is noise that looks like a required step.
    if ~isempty(getenv('ABC_DATA'))
        if ispc
            cmd = sprintf('$env:ABC_DATA = "%s"\n    %s', root, cmd);
        else
            cmd = sprintf('ABC_DATA="%s" %s', root, cmd);
        end
    end
    error('abc:nodata', ['%s not found.\n' ...
        'Looked in: %s\n' ...
        '           (%s)\n\n' ...
        'Either that is the wrong directory -- set ABC_DATA and retry --\n' ...
        'or the run does not exist yet. To generate it, from %s:\n\n' ...
        '    %s\n'], ...
        name, root, whence, repo, cmd);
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
