function plot_dos_shifted
%PLOT_DOS_SHIFTED  DOS vs energy and gate, with the Fermi level pinned to E = 0.
%
%   Energy on x, gate filling on y, DOS in colour, at one magnetic field.
%   Each row is shifted by its own chemical potential, so E = 0 is the Fermi
%   level at every gate voltage and the plot reads as "what the Fermi level is
%   sitting in" as the gate is swept.
%
%   The field is an editable box on the figure; type a value and press enter
%   and the map is rebuilt.  It snaps to the nearest field in the data file,
%   and the box shows what it snapped to.
%
%   mu is solved here rather than read from the DOS map, so this needs only
%   levels_<model>_<N>L.mat: for each dU the broadened DOS is integrated from
%   charge neutrality until it reaches the gate density n = kappa*dU.  When
%   the Fermi level lands in a gap the integral is flat, and mu is put in the
%   middle of the flat stretch, so E = 0 sits mid-gap rather than on a peak.
%
%   A function file, not a script, because the callback needs a closure.

% ======================================================================
%                              SETTINGS
% ======================================================================

model     = '6band';     % '6band' | '6band_minimal' | '2band'.  Live: there
                         % is a popup for it on the figure, so this is only
                         % the one it opens on.  All three exist on the same
                         % (B, dU) grid.
MODELS    = {'2band', '6band_minimal', '6band'};   % popup contents
                         % ('6band' is the historical name for the full
                         % 2N x 2N model; at nlayers = 6 it is 12x12)

nlayers   = 6;           % layers in the stack. Picks the data file and the
                         % top-layer index. Generate matching data with
                         %   python3 scripts/export_for_matlab.py full 6

stacking  = 'ABC';       % 'ABC' (rhombohedral) | 'ABA' (Bernal).  Picks the
                         % data file, and goes in the title: a plot that does
                         % not say which stack it is can be silently wrong,
                         % the same argument as nlayers.  ABA has no two-band
                         % model -- there are nlayers low-energy sites, not
                         % two -- so '2band' is dropped from MODELS when it is
                         % selected.  Generate matching data with
                         %   python3 scripts/export_for_matlab.py full 6 ABA

B0        = 9.0;         % starting field, T

GAMMA0    = 0.5e-3;      % broadening at 1 T, eV.  Live -- the DOS is built
                         % here from raw levels, so this is a real knob, and
                         % there is a box for it on the figure.
SCALING   = 'sqrtB';     % 'sqrtB' -> gamma = GAMMA0*sqrt(B) | 'const'.  Not
                         % on the figure; the strip is full.  One more popup
                         % if you want it.
LINESHAPE = 'gaussian';  % 'gaussian' | 'lorentzian'.  Popup on the figure.
                         % Gaussian is the right default: a Lorentzian's
                         % 1/E^2 tails make the in-gap DOS depend on how much
                         % of the spectrum is retained, and the gaps are the
                         % whole point of this plot.
SHAPES    = {'gaussian', 'lorentzian'};   % popup contents

TEMP_K    = 4.0;         % electron temperature, K.  Live, with a box on the
                         % figure.  Enters the DENSITY only: without it n(mu)
                         % is the T = 0 integral of the DOS and E_F steps
                         % between Landau indices far more abruptly than any
                         % measurement would.  sigma_T = pi*kB*T/sqrt(3)
                         % = 0.156 meV per kelvin, added to the disorder
                         % width in quadrature, so 4 K is 0.63 meV.
                         %
                         % It does NOT smear the plotted DOS.  That curve is
                         % the spectral function against energy, and a
                         % spectrum does not broaden because the electrons
                         % are warm -- only their occupation does.  (The
                         % 'ndos' map in plot_abc.m does apply it to both,
                         % because what that one plots is dn/dmu at E_F,
                         % which is an occupation derivative.)
                         % Set to 0 for the old T = 0 behaviour.

SCREENING = 3.5;         % interlayer screening on the gate lever arm,
                         % matching plot_abc.m.  n = kappa*dU is the bare
                         % electrostatic arm; screening means a given dU is
                         % actually held at S times that density.  Set to 1
                         % for the bare arm.  Live, with a box on the figure.
                         %
                         % Changing it re-picks which rows are shown, since
                         % filling = 4*S*dU/du_max ties each filling to one
                         % dU: raising S pulls the same FILL_LIM window in to
                         % smaller |dU|, so you see different spectra, not
                         % just different labels.  No reload -- the levels
                         % are already in memory and do not depend on S.
                         %
                         % Scales BOTH the filling axis and the density mu is
                         % solved at.  It has to be both: scaling only the
                         % axis, which this did until now, labels a row
                         % filling 14 while its Fermi level was solved as
                         % though it held filling 4.
                         %
                         % Unlike plot_abc.m's old pre-baked DOS maps this
                         % costs nothing -- mu is solved here from the raw
                         % levels, and the levels are eigenvalues of H(dU)
                         % that know nothing about the gate.

FILL_LIM  = [-5 5];      % gate range to plot, in SCREENED filling.  Rows of
                         % the file outside this are dropped.  The y axis is
                         % only as fine as the file's dU grid -- there is no
                         % interpolating along it, see the note below.

E_LIM     = [-60 60];    % energy window about the Fermi level, meV
NE        = 1200;        % energy samples
LOGSCALE  = true;        % log colour scale
DECADES   = 3;           % log floor, decades below the peak

% ======================================================================


% ABA has no two-band model: a Bernal stack has one non-dimer site per
% layer, so its low-energy subspace is nlayers-dimensional and there is
% nothing for a two-band projection to project onto.  Drop it rather than
% offer a file that will never exist.
if any(strcmpi(stacking, {'ABA', 'ABAB', 'bernal'}))
    MODELS = MODELS(~ismember(MODELS, {'2band', '2band_minimal'}));
    if any(strcmp(model, {'2band', '2band_minimal'}))
        model = '6band';
    end
end
stacklab = sprintf('%s %dL', upper(stacking), nlayers);

tags = struct('x6band', 'full', 'x6band_minimal', 'full_minimal', ...
              'x2band', 'two_band_minimal');
here = fileparts(mfilename('fullpath'));


NPHI_1T = 2.417989242e14;    % e/h, so a level holds NPHI_1T*B states/m^2
KB_EV   = 8.617333262e-5;    % Boltzmann constant, eV/K
G_SPIN  = 2;                 % both valleys are already in the level list

S = []; Ball = []; du = []; fl = []; n_m2 = []; cnp = []; rows = []; nDU = 0;
load_model(model);           % fails loudly before any figure appears

E = linspace(E_LIM(1), E_LIM(2), NE).';    % meV, relative to E_F

fig = figure('Color', 'w', 'Position', [60 80 1120 680]);
ax  = axes('Parent', fig, 'Position', [0.10 0.17 0.78 0.74]);
% Labels, colormap and colorbar are applied in redraw, not here: pcolor
% calls newplot, which resets the axes and would wipe anything set now.
cb = [];

uicontrol(fig, 'Style', 'text', 'Units', 'normalized', ...
    'Position', [0.014 0.03 0.036 0.035], 'BackgroundColor', 'w', ...
    'HorizontalAlignment', 'right', 'String', 'B (T):');
ed = uicontrol(fig, 'Style', 'edit', 'Units', 'normalized', ...
    'Position', [0.054 0.03 0.048 0.04], 'BackgroundColor', 'w', ...
    'String', num2str(B0), 'Callback', @(s, ~) redraw(str2double(get(s, 'String'))));

uicontrol(fig, 'Style', 'text', 'Units', 'normalized', ...
    'Position', [0.108 0.03 0.040 0.035], 'BackgroundColor', 'w', ...
    'HorizontalAlignment', 'right', 'String', 'model:');
popM = uicontrol(fig, 'Style', 'popupmenu', 'Units', 'normalized', ...
    'Position', [0.152 0.032 0.100 0.04], 'BackgroundColor', 'w', ...
    'String', MODELS, 'Value', max(1, find(strcmp(MODELS, model), 1)));
set(popM, 'Callback', @(s, ~) on_model(s));

uicontrol(fig, 'Style', 'text', 'Units', 'normalized', ...
    'Position', [0.260 0.03 0.065 0.035], 'BackgroundColor', 'w', ...
    'HorizontalAlignment', 'right', 'String', 'gamma0 (meV):');
edG = uicontrol(fig, 'Style', 'edit', 'Units', 'normalized', ...
    'Position', [0.329 0.03 0.048 0.04], 'BackgroundColor', 'w', ...
    'String', num2str(GAMMA0*1e3, '%.3g'));
set(edG, 'Callback', @(s, ~) on_gamma(s));

uicontrol(fig, 'Style', 'text', 'Units', 'normalized', ...
    'Position', [0.385 0.03 0.030 0.035], 'BackgroundColor', 'w', ...
    'HorizontalAlignment', 'right', 'String', 'T (K):');
edT = uicontrol(fig, 'Style', 'edit', 'Units', 'normalized', ...
    'Position', [0.419 0.03 0.042 0.04], 'BackgroundColor', 'w', ...
    'String', num2str(TEMP_K, '%.3g'));
set(edT, 'Callback', @(s, ~) on_temp(s));

uicontrol(fig, 'Style', 'text', 'Units', 'normalized', ...
    'Position', [0.469 0.03 0.065 0.035], 'BackgroundColor', 'w', ...
    'HorizontalAlignment', 'right', 'String', 'screening:');
edSc = uicontrol(fig, 'Style', 'edit', 'Units', 'normalized', ...
    'Position', [0.538 0.03 0.048 0.04], 'BackgroundColor', 'w', ...
    'String', num2str(SCREENING, '%.3g'));
set(edSc, 'Callback', @(s, ~) on_screening(s));

popS = uicontrol(fig, 'Style', 'popupmenu', 'Units', 'normalized', ...
    'Position', [0.594 0.032 0.100 0.04], 'BackgroundColor', 'w', ...
    'String', SHAPES, ...
    'Value', max(1, find(strcmpi(SHAPES, LINESHAPE), 1)));
set(popS, 'Callback', @(s, ~) on_shape(s));

note = uicontrol(fig, 'Style', 'text', 'Units', 'normalized', ...
    'Position', [0.704 0.03 0.290 0.035], 'BackgroundColor', 'w', ...
    'HorizontalAlignment', 'left', 'String', '');

redraw(B0);

    function on_gamma(src)
        v = str2double(get(src, 'String')) * 1e-3;
        if ~isfinite(v) || v <= 0
            set(src, 'String', num2str(GAMMA0*1e3, '%.3g'));
            set(note, 'String', 'gamma0 must be a positive number of meV');
            return;
        end
        GAMMA0 = v;
        redraw(str2double(get(ed, 'String')));
    end

    function on_temp(src)
        v = str2double(get(src, 'String'));
        if ~isfinite(v) || v < 0
            set(src, 'String', num2str(TEMP_K, '%.3g'));
            set(note, 'String', 'T must be zero or a positive number of K');
            return;
        end
        TEMP_K = v;
        redraw(str2double(get(ed, 'String')));
    end

    function on_screening(src)
        v = str2double(get(src, 'String'));
        if ~isfinite(v) || v <= 0
            set(src, 'String', num2str(SCREENING, '%.3g'));
            set(note, 'String', 'screening must be a positive number');
            return;
        end
        old = SCREENING; SCREENING = v;
        try
            select_rows();          % re-picks the rows: no reload needed
        catch err
            SCREENING = old; select_rows();
            set(src, 'String', num2str(SCREENING, '%.3g'));
            set(note, 'String', regexprep(err.message, '\s+', ' '));
            return;
        end
        redraw(str2double(get(ed, 'String')));
    end

    function on_shape(src)
        LINESHAPE = SHAPES{get(src, 'Value')};
        redraw(str2double(get(ed, 'String')));
    end

    function on_model(src)
        want = MODELS{get(src, 'Value')};
        try
            load_model(want);
        catch err
            % put the popup back: the old model is still loaded and still
            % on screen, so the two must agree
            set(src, 'Value', max(1, find(strcmp(MODELS, model), 1)));
            set(note, 'String', regexprep(err.message, '\s+', ' '));
            return;
        end
        % redraw rebuilds the surface from scratch, so nothing here has to
        % resize it -- which also means a model on a different dU grid
        % would just work
        redraw(str2double(get(ed, 'String')));
    end

    function load_model(want)
        % Swap in another model's levels.  Nothing is assigned until the
        % file is known good, so a bad pick leaves the figure and its data
        % still agreeing with each other.
        if ~isfield(tags, ['x' want])
            error('abc:model', 'model must be 6band, 6band_minimal or 2band');
        end
        tg = tags.(['x' want]);
        [Snew, ff] = abc_datafile('levels', tg, nlayers, '', stacking);
        Sold = S; mold = model;
        S = Snew; model = want;
        try
            select_rows();
        catch err                       % unusable: put the old one back
            S = Sold; model = mold;
            rethrow(err);
        end
        Ball = S.B_T(:);
        fprintf('%s   %d dU rows of %d, %d fields %.2f-%.2f T\n', ...
                model, nDU, numel(S.dU_eV), numel(Ball), ...
                min(Ball), max(Ball));
    end

    function select_rows()
        % Which rows of the file to plot, and the gate axis they sit on.
        % Separate from load_model because SCREENING changes the answer and
        % must not cost a reload -- these files are over 150 MB.
        %
        % Each filling is attached to one dU: filling = 4*S*dU/du_max, so
        % raising S pulls the same FILL_LIM window in to smaller |dU|, which
        % selects a different set of rows AND a different set of spectra.
        flx = SCREENING * S.filling_moire(:);
        rw = find(flx >= FILL_LIM(1) - 1e-9 & flx <= FILL_LIM(2) + 1e-9);
        if isempty(rw)
            error('abc:fill', ['no dU falls inside FILL_LIM = [%g %g] at ' ...
                'screening x%g; the file spans filling %.2f to %.2f'], ...
                FILL_LIM(1), FILL_LIM(2), SCREENING, flx(1), flx(end));
        end

        % (:) on every one of these.  dU_eV, n_m2 and cnp_meV come back from
        % load as ROW vectors, and indexing a row with a column of indices
        % keeps it a row -- so `mu - cnp` would broadcast to nDU x nDU
        % instead of subtracting elementwise, and sprintf would then recycle
        % its format over the whole matrix.
        du = colvec(S.dU_eV(rw));   fl = colvec(flx(rw));
        % SCREENING scales the density mu is solved at, not just the axis
        % label -- see the note at the setting.  n_m2 and fl must carry the
        % same factor.
        n_m2 = SCREENING * colvec(S.n_m2(rw));
        cnp  = colvec(S.cnp_meV(rw));
        rows = rw(:); nDU = numel(rw);

        % The y axis is NOT interpolated, deliberately.  Levels move about
        % 4.7 meV per 10 meV of dU, several times the linewidth, so neither
        % the level list nor the finished image survives interpolation along
        % dU: interpolating the sorted level list swaps branches across the
        % zero-mode multiplet and invents levels inside gaps, and
        % interpolating the image turns a peak that moves 3-4 linewidths per
        % row into detached blobs.  The cure is a finer dU grid in the data
        % file (NDU / DU_REFINE_LEV in scripts/export_for_matlab.py), which
        % is cheap -- the levels stage is a few minutes per model.
        %
        % No uniformity check: redraw draws with pcolor on cell edges, which
        % is correct whether or not the retained rows are evenly spaced.
        % They usually are not -- SCREENING decides how far out of the
        % refined dU window the FILL_LIM selection reaches.
        dstep = diff(du);
        fprintf(['filling %.2f to %.2f (lever arm x%.3g for screening), ' ...
                 'dU %.1f to %.1f meV, step %.3f meV\n'], fl(1), fl(end), ...
                SCREENING, du(1)*1e3, du(end)*1e3, ...
                min([dstep(:); inf])*1e3);
    end

    function redraw(Breq)
        if ~isfinite(Breq)
            set(note, 'String', 'not a number'); return;
        end
        [~, ib] = min(abs(Ball - Breq));
        B = Ball(ib);
        set(ed, 'String', num2str(B, '%.3f'));

        g = gamma_of(GAMMA0, SCALING, B) * 1e3;      % disorder width, meV
        % Thermal smearing of the OCCUPATION only -- see the note at TEMP_K.
        % -df/dE has standard deviation pi*kB*T/sqrt(3), added in quadrature.
        % gOcc drives n(mu); g alone drives the DOS curve that gets plotted.
        sT   = (pi/sqrt(3)) * KB_EV * TEMP_K * 1e3;  % meV
        gOcc = sqrt(g^2 + sT^2);
        deg = G_SPIN * NPHI_1T * B;                  % states/m^2 per level

        % Build on a wide absolute grid first: mu has to be found before the
        % rows can be shifted onto the common relative axis.
        %
        % mu comes from a cumtrapz on this grid, so the grid has to resolve
        % gamma -- and gamma is a live box now, so it can be set small.  The
        % old fixed 4000 points is 0.13 meV, fine at the 1.5 meV default but
        % only two samples per linewidth by 0.3 meV.  Six per linewidth,
        % capped so a tiny gamma degrades loudly in the status strip rather
        % than wedging the figure.
        % gOcc, since that is the width the integrand actually carries --
        % raising T therefore relaxes this grid rather than straining it.
        nAbs = min(40000, max(4000, ceil(520/(gOcc/6)) + 1));
        Eabs = linspace(-260, 260, nAbs).';
        perGam = gOcc / (520/(nAbs - 1));     % samples per linewidth
        D = zeros(nDU, NE);
        mu = nan(nDU, 1);
        for j = 1:nDU
            jj = rows(j);                  % index into the file's dU axis
            nlev = S.n_levels(ib, jj);
            if nlev == 0, continue; end
            lv = reshape(S.energy_meV(ib, jj, 1:nlev), 1, []);

            % gOcc, not g: this integral is only ever used to find mu, and
            % that is where the Fermi function belongs.
            Dabs = deg * sum(lineshape(Eabs - lv, gOcc, LINESHAPE), 2);
            cum  = cumtrapz(Eabs, Dabs);
            cum  = cum - interp1(Eabs, cum, cnp(j));   % density measured from CNP
            mu(j) = mu_at(Eabs, cum, n_m2(j));

            % Evaluate the lineshape straight onto the shifted axis instead
            % of resampling Dabs off the Eabs grid.  Same cost, and the
            % plotted row carries no interpolation error at all -- so the
            % energy axis is exact however coarse Eabs is.  Eabs is still
            % needed above, but only for the integral that fixes mu.
            D(j, :) = deg * sum(lineshape((E + mu(j)) - lv, g, LINESHAPE), 2).';
        end
        D = D * 1e3 / 1e4;                 % 1/m^2/meV -> cm^-2 eV^-1

        % NOT imagesc.  The y axis is gate filling, and each row sits at the
        % filling of its own dU -- a spacing that is NOT uniform once
        % SCREENING pulls the retained rows outside the refined dU window.
        % At the default 3.5 the selection lands exactly on the refined
        % block and the two agree, but by S = 3 the rows run 0.417 to 1.667
        % meV apart, and imagesc draws every row at equal height whatever
        % its true spacing -- compressing the axis where the grid is dense.
        % pcolor on cell edges is correct for an uneven grid and
        % pixel-identical on an even one.
        cla(ax);
        pcolor(ax, edges(E), edges(fl), pad(D));
        shading(ax, 'flat'); set(ax, 'YDir', 'normal'); hold(ax, 'on');
        xline(ax, 0, 'w-', 'Alpha', 0.6, 'LineWidth', 1.0);
        % Everything below has to be re-applied after pcolor: it calls
        % newplot, which resets the axes and drops the labels and colorbar.
        colormap(ax, parula);
        if isempty(cb) || ~isvalid(cb), cb = colorbar(ax); end
        cb.Label.String = 'DOS  (cm^{-2} eV^{-1})';
        xlabel(ax, 'energy relative to E_F  (meV)');
        ylabel(ax, 'gate filling  (states per moire cell)');
        box(ax, 'on'); set(ax, 'Layer', 'top', 'TickDir', 'out');
        pk = max(D(:));
        if LOGSCALE && pk > 0
            set(ax, 'ColorScale', 'log');
            clim(ax, [pk*10^(-DECADES), pk]);
        else
            set(ax, 'ColorScale', 'linear'); clim(ax, [0 max(pk, eps)]);
        end
        xlim(ax, E_LIM); ylim(ax, [min(fl) max(fl)]);
        title(ax, sprintf(['%s:  B = %.3f T,  \\gamma = %.2f meV,  %s,  ' ...
            'T = %.3g K (occupation width %.2f meV).' ...
            '   E = 0 is E_F at every gate'], ...
            [stacklab '  ' strrep(model, '_', '\_')], ...
            B, g, LINESHAPE, TEMP_K, gOcc));
        msg = sprintf(['snapped to %.3f T (nearest of %d).  mu spans %.1f ' ...
            'to %.1f meV about neutrality.'], B, numel(Ball), ...
            min(mu - cnp), max(mu - cnp));
        if perGam < 4
            msg = sprintf(['%s  WARNING: only %.1f integration samples per ' ...
                'linewidth -- mu is undersampled, raise gamma0.'], ...
                msg, perGam);
        end
        set(note, 'String', msg);
        drawnow limitrate;
    end
end

% ======================================================================
function mu = mu_at(E, n_of_E, target)
%MU_AT  Energy at which the integrated density reaches `target`.
%   In a gap the integral is flat over a range of E and the Fermi level is
%   not pinned; the middle of that range is taken, so E = 0 plots mid-gap.
lo = find(n_of_E <= target, 1, 'last');
hi = find(n_of_E >= target, 1, 'first');
if isempty(lo), mu = E(1); return; end
if isempty(hi), mu = E(end); return; end
if hi > lo
    d = n_of_E(hi) - n_of_E(lo);
    if d <= 0, mu = 0.5*(E(lo) + E(hi)); return; end
    mu = E(lo) + (target - n_of_E(lo)) * (E(hi) - E(lo)) / d;
else
    mu = 0.5*(E(hi) + E(lo));      % flat stretch: sit in the middle
end
end

function e = edges(c)
% Cell edges from cell centres: midpoints inside, half a cell at each end.
% Handles an uneven grid, which is the point.  Same as in plot_abc.m.
c = c(:).';
if isscalar(c), e = [c-0.5, c+0.5]; return; end
m = 0.5*(c(1:end-1) + c(2:end));
e = [2*c(1)-m(1), m, 2*c(end)-m(end)];
end

function P = pad(D)
% pcolor with shading flat drops the last row and column, so grow the data
% by one of each to keep every cell visible.
P = D([1:end, end], [1:end, end]);
end

function v = colvec(x)
% Force a column.  Orientation matters here: mu is a column, so a row cnp
% would turn mu-cnp into an outer difference rather than an elementwise one.
v = x(:);
end

function g = gamma_of(g0, scaling, B)
switch lower(scaling)
    case 'sqrtb', g = g0 .* sqrt(B);
    case 'const', g = g0 .* ones(size(B));
    otherwise,    error('abc:scaling', 'SCALING must be sqrtB or const');
end
end

function y = lineshape(x, g, shape)
switch lower(shape)
    case 'gaussian',   y = exp(-0.5*(x./g).^2) ./ (g*sqrt(2*pi));
    case 'lorentzian', y = g ./ (pi*(x.^2 + g.^2));
    otherwise, error('abc:shape', 'LINESHAPE must be gaussian or lorentzian');
end
end
