function [S, f, name] = abc_datafile(kind, tag, nlayers, suffix, stacking)
%ABC_DATAFILE  Load a generated .mat, checking it is the stack you asked for.
%
%   S              = ABC_DATAFILE(kind, tag, nlayers)
%   [S, f, name]   = ABC_DATAFILE(kind, tag, nlayers, suffix)
%   [S, f, name]   = ABC_DATAFILE(kind, tag, nlayers, suffix, stacking)
%
%   Returns the loaded struct, and optionally its full path and bare name
%   for messages and titles.
%
%   kind     'levels' | 'dosmap' | 'zerofield' | 'semiclassical'
%   tag      canonical model name, e.g. 'full', 'full_minimal',
%            'two_band_minimal'
%   nlayers  number of graphene layers in the stack
%   suffix   optional extra, e.g. '_g1meV' or '_s3.5'.  Pass '' if you want
%            to give a stacking and have no suffix.
%   stacking 'ABC' (rhombohedral, the default) or 'ABA' (Bernal)
%
%   The filename convention is  <kind>_[ABA_]<tag>_<N>L<suffix>.mat  and it
%   is built in exactly one other place, `abc_ll/matio.py::data_name`.
%   Change both together.
%
%   THE STACKING TAG APPEARS ONLY FOR ABA.  An untagged name means ABC,
%   which is what every file generated before stacking became a free
%   parameter is.  Tagging ABC too would have been more symmetric but would
%   have invalidated the existing six-layer runs -- the DOS map alone cost
%   5.4 hours -- for no physics.  So a file with no `stacking` field inside
%   it is an old ABC file and is accepted only for an ABC request; asking
%   for ABA and being handed one errors rather than plotting.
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

if nargin < 4 || isempty(suffix),   suffix   = '';    end
if nargin < 5 || isempty(stacking), stacking = 'ABC'; end

stacking = upper(stacking);
if strcmp(stacking, 'ABAB') || strcmp(stacking, 'BERNAL')
    stacking = 'ABA';
elseif strcmp(stacking, 'RHOMBOHEDRAL')
    stacking = 'ABC';
end
if ~ismember(stacking, {'ABC', 'ABA'})
    error('abc:stacking', ...
          'stacking must be ''ABC'' or ''ABA'', got ''%s''.', stacking);
end

here = fileparts(mfilename('fullpath'));
% No tag for ABC -- see the header.  Must match matio.py::data_name.
if strcmp(stacking, 'ABC')
    stag = '';
else
    stag = [stacking '_'];
end
name = sprintf('%s_%s%s_%dL%s.mat', kind, stag, tag, nlayers, suffix);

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
    cmd = sprintf('& "%s" scripts/export_%s.py %s %d %s', ...
                  py, kindscript(kind), tag, nlayers, stacking);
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

% Same reasoning as the layer count, and for the same reason: an ABA file
% read as ABC gives a plot that looks entirely reasonable and is entirely
% wrong.  A file with no `stacking` field predates this being a free
% parameter, so it is ABC -- accept it only as ABC.
if ~isfield(S, 'stacking')
    if ~strcmp(stacking, 'ABC')
        error('abc:nostacking', ['%s carries no stacking field, so it ' ...
            'predates stacking being a free parameter and is ABC. You ' ...
            'asked for %s. Regenerate it:\n    ... %s %d %s\n'], ...
            name, stacking, tag, nlayers, stacking);
    end
elseif ~strcmp(strtrim(char(S.stacking)), stacking)
    error('abc:stackmismatch', ...
        '%s is named %s but contains stacking = ''%s''.', ...
        name, stacking, strtrim(char(S.stacking)));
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
