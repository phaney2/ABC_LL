function nu = abc_nu_lines(nlayers, nmax)
%ABC_NU_LINES  Landau fillings at which a rhombohedral stack has a gap.
%
%   nu = ABC_NU_LINES(nlayers)
%   nu = ABC_NU_LINES(nlayers, nmax)      stop at |nu| <= nmax
%
%   The counting follows from the layer count and nothing else.  The lowest
%   Landau level of an N-layer rhombohedral stack is N-fold degenerate in
%   orbital index (n = 0 .. N-1), because the chiral coupling is
%   (a^dagger)^N and that has N zero modes.  With valley and spin the
%   zero-mode multiplet therefore holds 4N states and straddles charge
%   neutrality, spanning nu = -2N to +2N.  The first gap is at nu = +-2N,
%   and every level above it is the usual 4-fold (valley x spin):
%
%       nu = +-2N, +-(2N+4), +-(2N+8), ...
%
%   Trilayer:   +-6, +-10, +-14, ...
%   Six layers: +-12, +-16, +-20, ...
%
%   Not plain multiples of 4, and not the same sequence at two different
%   layer counts -- which is exactly why this is computed rather than
%   written out as a constant.
%
%   A displacement field lifts the valley degeneracy, so at finite dU extra
%   gaps open at even nu between these.

if nargin < 2 || isempty(nmax), nmax = 2*nlayers + 24; end

first = 2*nlayers;
pos   = first:4:nmax;
if isempty(pos), pos = first; end
nu = [-fliplr(pos), pos];
end
