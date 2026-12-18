function nu = abc_nu_lines(nlayers, nmax)
%ABC_NU_LINES  Landau fillings at which a multilayer stack has a gap.
%
%   nu = ABC_NU_LINES(nlayers)
%   nu = ABC_NU_LINES(nlayers, nmax)      stop at |nu| <= nmax
%
%   The counting follows from the layer count and nothing else -- and, as it
%   happens, NOT from the stacking order, so there is no stacking argument.
%   The lowest Landau level of an N-layer stack is N-fold degenerate in
%   orbital index, by two different routes:
%
%     ABC (rhombohedral): the chiral coupling is (a^dagger)^N, which has N
%       zero modes.
%     ABA (Bernal): the stack splits into floor(N/2) bilayer-like blocks
%       with two zero modes each, plus one monolayer-like block with one
%       zero mode when N is odd.  That also sums to N.
%
%   With valley and spin the zero-mode multiplet therefore holds 4N states
%   and straddles charge neutrality, spanning nu = -2N to +2N.  The first
%   gap is at nu = +-2N, and every level above it is the usual 4-fold
%   (valley x spin):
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
%   WHAT THE STACKING DOES CHANGE is how that multiplet SPLITS, which these
%   lines do not describe.  A displacement field lifts the valley degeneracy
%   for either stacking, so at finite dU extra gaps open at even nu between
%   these.  An odd-N Bernal stack splits the valleys even at dU = 0, because
%   it has no inversion centre (measured: 8.9 meV at N = 3, B = 7 T), and it
%   keeps an ungapped Dirac block at every dU -- so for odd-N ABA these
%   lines mark where gaps may open, not where they certainly do.

if nargin < 2 || isempty(nmax), nmax = 2*nlayers + 24; end

first = 2*nlayers;
pos   = first:4:nmax;
if isempty(pos), pos = first; end
nu = [-fliplr(pos), pos];
end
