function plot_abc
%PLOT_ABC  ABC (rhombohedral) multilayer graphene Landau-level DOS.
%
%   Everything you need to change is in the SETTINGS block below.
%
%   datatoplot = 'Edos'  DOS versus energy (Y) and magnetic field (X),
%                        at one interlayer potential. The Landau fan.
%                'ndos'  DOS at the Fermi level versus gate filling (X)
%                        and magnetic field (Y).
%
%   model      = '6band'          full model, gamma0..gamma4 and delta
%                '6band_minimal'  gamma0 and gamma1 only
%                '2band'          effective two-band (A1, B3) model
%
%   'ndos' is interactive: the model and the screening factor are controls
%   on the figure, so the starting values below are only defaults.  Picking
%   a model reloads its map; typing a screening factor rescales the filling
%   axis and the constant-nu lines together and redraws.  'Edos' is a
%   one-shot plot with no controls -- it rebuilds the DOS from raw levels,
%   which is far too slow to drive from a callback.
%
%   A function file, not a script, because those callbacks need a closure.
%   The consequence is that nothing is left in the base workspace when it
%   finishes; put a breakpoint in `redraw` if you need to poke at the data.
%
%   Data comes from  python3 scripts/export_for_matlab.py  (set MODEL).
%
%   For 'Edos' the DOS is built here from raw Landau levels, so the
%   broadening below is live. For 'ndos' it was applied on the Python side
%   (finding E_F needs a linewidth), so GAMMA0 is ignored and the value
%   actually used is printed and shown in the title.

% close all;
% 
% ======================================================================
%                              SETTINGS
% ======================================================================

datatoplot = 'ndos';        % 'Edos' | 'ndos'
model      = '6band';       % '6band' | '6band_minimal' | '2band'
                            % ('6band' is the historical name for the full
                            % 2N x 2N model; at nlayers = 6 it is 12x12)

nlayers    = 6;             % number of graphene layers in the stack.  Picks
                            % the data file, the top-layer index and the
                            % Landau filling sequence -- all three, which is
                            % why it is one setting and not three.  Generate
                            % matching data with
                            %   python3 scripts/export_for_matlab.py full 6


stacking   = 'ABC';         % 'ABC' (rhombohedral) | 'ABA' (Bernal).  Picks
                            % the data file, and goes in the title: a plot
                            % that does not say which stack it is can be
                            % silently wrong, the same argument as nlayers.
                            % ABA has no two-band model -- there are nlayers
                            % low-energy sites, not two -- so the '2band'
                            % entry is dropped from MODELS below when it is
                            % selected.  Generate matching data with
                            %   python3 scripts/export_for_matlab.py full 6 ABA

MODELS     = {'2band', '6band_minimal', '6band'};   % 'ndos': popup contents

SCREENING  = 1;             % 'ndos': interlayer screening on the gate lever
                            % arm.  The bare arm is n = kappa*dU, 4 states per
                            % moire cell at dU = 200 meV.  The layers
                            % redistribute charge against the applied drop, so
                            % a given dU needs more gate; Thomas-Fermi with the
                            % computed zero-field DOS puts it at 3-4.
                            %
                            % This PICKS A FILE, like MAP_GAMMA0 -- it is not
                            % a live knob, and cannot be.  Screening scales
                            % kappa, so E_F at each dU is solved at S*kappa*dU
                            % and the whole fan moves: filling = 4*S*dU/du_max,
                            % so at fixed filling a larger S means a SMALLER
                            % dU, and filling 4 at S = 3.5 is a 57 meV
                            % displacement field, not a 200 meV one.  Different
                            % spectrum, different gaps -- no relabelling of an
                            % axis can produce it.
                            %
                            % Rescaling the axis instead, which this script
                            % used to do, is worse than useless: the map still
                            % carries E_F solved at the bare density, so its
                            % gaps land on non-integer Landau filling.  At
                            % 9.97 T the bare gaps sit at 2.01, 3.89, 5.99,
                            % 10.02, 11.98, 13.95, ...  -- the +-6, 10, 14, 18
                            % sequence plus the even-nu gaps dU opens by
                            % splitting the valleys.  Stretched by 3.5 they
                            % read 7.04, 13.61, 20.97, ..., which cannot be a
                            % gap sequence.
                            %
                            % Make another value with, in bash:
                            %   SCREENING=2 SKIP_LEVELS=1 GAMMA0=0.0002 \
                            %   BMIN=2.5 BMAX=15 NB_MAP=150 python3 \
                            %   scripts/export_for_matlab.py 6band

TOP_LAYER  = false;         % true = weight by the top layer only.  Layers are
                            % [bottom middle top] and the top one sits at
                            % u3 = +dU/2, so it is the one that empties as dU
                            % goes negative.  'Edos' weights each level by its
                            % top-layer fraction; 'ndos' uses the stored
                            % layer-resolved DOS.  Note this is a projection,
                            % not a separate calculation: the level positions
                            % are unchanged, only their weight in the map.

GAMMA0     = 2.0e-4;        % broadening at 1 T, in eV.  LIVE in both
                            % views, and there is a box for it on the 'ndos'
                            % figure.  Both paths build the DOS here from raw
                            % levels, so nothing is pre-broadened any more --
                            % the old MAP_GAMMA0, which picked one of a set of
                            % pre-broadened dosmap files, is gone with it.

SCALING    = 'sqrtB';       % 'sqrtB' -> gamma = GAMMA0*sqrt(B) | 'const'
LINESHAPE  = 'gaussian';    % 'gaussian' | 'lorentzian'

TEMP_K     = 4.0;           % 'ndos': electron temperature, K.  LIVE, with a
                            % box on the figure.  Enters n(mu): without it
                            % the occupation is a T = 0 step and E_F jumps
                            % between Landau indices far more abruptly than
                            % any measurement would show.
                            %
                            % It adds to the disorder width in quadrature,
                            % sigma_T = pi*kB*T/sqrt(3) = 0.156 meV per
                            % kelvin, so 4 K is 0.63 meV -- comparable to
                            % GAMMA0 = 0.2 meV at 10 T, which is why the
                            % default is here rather than at base
                            % temperature.  Set to 0 for the old T = 0
                            % behaviour.

DU_PLOT    = 0.0;           % 'Edos': interlayer potential to show, in eV
E_LIM      = [];            % 'Edos': energy axis, meV. [] = from the file
B_LIM      = [];            % both: field range, T. [] = from the file
FILL_LIM   = [-5 5];        % 'ndos': filling axis. [] = the whole file.  The
                            % dU this spans depends on the file's lever arm:
                            % filling 5 is dU = 250 meV at S = 1 (past the
                            % end of the data) but only 71.4 meV at S = 3.5.

NORMALISE  = true;          % 'ndos': divide each field by its own median.
                            % The oscillations ride on a large smooth
                            % background, so without this the fan is
                            % invisible.


% 'ndos': which constant-Landau-filling lines to draw.
%
% The counting follows from the layer count, so abc_nu_lines computes it:
% an N-layer stack has a 4N-fold zero-mode multiplet straddling neutrality,
% so the first gap is at nu = +-2N and the sequence steps by 4 from there.
% Trilayer +-6,10,14,...; six layers +-12,16,20,...  Not plain multiples of
% 4, and not the same at two layer counts. A displacement field lifts the
% valley degeneracy, so at finite dU extra gaps open at even nu between
% these. Set to an explicit vector to override.
NU_LINES   = [];

NU_COLOR   = [1 1 1];       % 'ndos': colour of the constant-nu lines
NU_ALPHA   = 0.9;           % 0 invisible, 1 solid
NU_LW      = 1.3;           % line width, points
NU_FS      = 9;             % label font size

B_FLOOR    = 0;             % 'ndos': extend the field axis down to this, even
                            % though the data stops at min(B).  The lines are
                            % straight through the origin, so showing the
                            % origin is what makes the construction readable.
                            % [] = start at the lowest field in the file.

NODATA     = [0.18 0.18 0.18];
                            % 'ndos': axes background, seen below min(B) and
                            % wherever E_F was unreachable.  Must NOT be white
                            % or the white fan lines vanish over the empty
                            % strip; must not be a parula colour either, or
                            % "no data" reads as a DOS value.
LOGSCALE   = true;          % 'Edos': log colour scale
DECADES    = 4;             % 'Edos': log floor, decades below the peak

% ======================================================================

here = fileparts(mfilename('fullpath'));

% ABA has no two-band model: a Bernal stack has one non-dimer site per
% layer, so its low-energy subspace is nlayers-dimensional and there is
% nothing for a two-band projection to project onto.  Drop it rather than
% let the popup offer a file that will never exist.
if strcmpi(stacking, 'ABA') || strcmpi(stacking, 'ABAB') || ...
        strcmpi(stacking, 'bernal')
    MODELS = MODELS(~ismember(MODELS, {'2band', '2band_minimal'}));
    if any(strcmp(model, {'2band', '2band_minimal'}))
        model = '6band';
    end
end
stacklab = sprintf('%s %dL', upper(stacking), nlayers);

tags = struct('x6band', 'full', 'x6band_minimal', 'full_minimal', ...
              'x2band', 'two_band_minimal');   % see plot_abc_slider.m:
                             % the extended two-band model's dU correction
                             % breaks down at finite Landau index
if ~isfield(tags, ['x' model])
    error('abc:model', 'model must be 6band, 6band_minimal or 2band');
end
tag = tags.(['x' model]);

TOP = nlayers;              % layer_weight index of the top layer (+dU/2)
if isempty(NU_LINES), NU_LINES = abc_nu_lines(nlayers); end

NPHI_1T = 2.417989242e14;   % e/h, so n_phi = NPHI_1T*B  [m^-2]
KB_EV   = 8.617333262e-5;   % Boltzmann constant, eV/K
G_SPIN  = 2;

L = [];                     % levels_<tag>.mat, swapped by the model popup
MAP = [];                   % E_F and DOS(E_F), rebuilt by solve_map
ax = []; cb = []; note = [];

switch lower(datatoplot)
% ---------------------------------------------------------------- Edos
case 'edos'
    [S, f] = abc_datafile('levels', tag, nlayers, '', stacking);
    fprintf('%s   %s   %s\n', datatoplot, model, f);

    B = S.B_T(:);
    [~, iu] = min(abs(S.dU_eV - DU_PLOT));
    if isempty(B_LIM), B_LIM = [min(B) max(B)]; end
    keep = find(B >= B_LIM(1) & B <= B_LIM(2));
    B = B(keep);
    if isempty(E_LIM), E_LIM = [-1 1]*S.energy_window_eV*1e3; end

    % The grid must resolve gamma at the LOWEST field, where gamma ~ sqrt(B)
    % is smallest. Too coarse and the levels alias into dashes that read as
    % structure.
    gmin = gamma_of(GAMMA0, SCALING, min(B));
    nE   = ceil(diff(E_LIM)/(gmin*1e3/2)) + 1;
    E    = linspace(E_LIM(1), E_LIM(2), nE).' * 1e-3;
    fprintf('dU = %.1f meV,  B = %.2f-%.2f T,  %d energy points\n', ...
            S.dU_meV(iu), B(1), B(end), nE);
    fprintf('gamma = %.3f meV at %.2f T (CNP at %.3f meV)\n', ...
            gmin*1e3, min(B), S.cnp_meV(iu));

    if TOP_LAYER && ~isfield(S, 'layer_weight')
        error('abc:nolayers', ['%s has no layer_weight, so TOP_LAYER is ' ...
            'unavailable.\nRegenerate it with:\n' ...
            '    python3 scripts/export_for_matlab.py %s'], f, tag);
    end

    D = zeros(nE, numel(B));
    for a = 1:numel(B)
        i = keep(a);
        n  = S.n_levels(i, iu);
        lv = reshape(S.energy_eV(i, iu, 1:n), 1, []);
        g  = gamma_of(GAMMA0, SCALING, B(a));
        if TOP_LAYER
            % layer_weight is the fraction of the level on each layer and the
            % rows sum to 1, so this is a weighted sum, not a selection
            w = reshape(S.layer_weight(i, iu, 1:n, TOP), 1, []);
        else
            w = ones(1, n);
        end
        D(:, a) = G_SPIN * NPHI_1T * B(a) * ...
                  sum(w .* lineshape(E - lv, g, LINESHAPE), 2);
    end
    D = D / 1e4;                                % cm^-2 eV^-1

    figure('Color', 'w', 'Position', [80 80 900 620]);
    imagesc(B, E*1e3, D); set(gca, 'YDir', 'normal');
    if LOGSCALE
        set(gca, 'ColorScale', 'log');
        clim([max(D(:))*10^(-DECADES), max(D(:))]);
    end
    colormap(parula); cbe = colorbar;
    cbe.Label.String = ['DOS' layer_tag(TOP_LAYER) '  (cm^{-2} eV^{-1})'];
    yline(S.cnp_meV(iu), 'w-', 'Alpha', 0.5);
    xlabel('magnetic field  B  (T)');
    ylabel('energy  E  (meV)');
    title([stacklab '  ' strrep(model, '_', '\_') ',  \DeltaU = ' ...
           num2str(S.dU_meV(iu), '%.0f') ' meV,  ' ...
           '\gamma = ' num2str(GAMMA0*1e3, '%.2f') ' meV' ...
           scaling_tex(SCALING) ', ' LINESHAPE layer_tag(TOP_LAYER)]);
    box on; set(gca, 'Layer', 'top', 'TickDir', 'out');

% ---------------------------------------------------------------- ndos
case 'ndos'
    ndos_ui();

otherwise
    error('abc:what', 'datatoplot must be Edos or ndos');
end

% ======================================================================
%                      nested: the interactive ndos map
% ======================================================================

    function ndos_ui()
        load_levels(model);          % fails loudly before a figure appears

        fig = figure('Color', 'w', 'Position', [80 80 1000 700]);
        ax  = axes('Parent', fig, 'Position', [0.10 0.19 0.76 0.70]);

        uicontrol(fig, 'Style', 'text', 'Units', 'normalized', ...
            'Position', [0.035 0.055 0.055 0.032], 'BackgroundColor', 'w', ...
            'HorizontalAlignment', 'right', 'String', 'model:');
        popM = uicontrol(fig, 'Style', 'popupmenu', 'Units', 'normalized', ...
            'Position', [0.095 0.06 0.155 0.035], 'BackgroundColor', 'w', ...
            'String', MODELS, 'Value', max(1, find(strcmp(MODELS, model), 1)));
        set(popM, 'Callback', @(src, ~) on_model(src));

        uicontrol(fig, 'Style', 'text', 'Units', 'normalized', ...
            'Position', [0.265 0.055 0.09 0.032], 'BackgroundColor', 'w', ...
            'HorizontalAlignment', 'right', 'String', 'gamma0 (meV):');
        edG = uicontrol(fig, 'Style', 'edit', 'Units', 'normalized', ...
            'Position', [0.36 0.06 0.06 0.038], 'BackgroundColor', 'w', ...
            'String', num2str(GAMMA0*1e3, '%.3g'));
        set(edG, 'Callback', @(src, ~) on_gamma(src));

        uicontrol(fig, 'Style', 'text', 'Units', 'normalized', ...
            'Position', [0.432 0.055 0.038 0.032], 'BackgroundColor', 'w', ...
            'HorizontalAlignment', 'right', 'String', 'T (K):');
        edT = uicontrol(fig, 'Style', 'edit', 'Units', 'normalized', ...
            'Position', [0.475 0.06 0.05 0.038], 'BackgroundColor', 'w', ...
            'String', num2str(TEMP_K, '%.3g'));
        set(edT, 'Callback', @(src, ~) on_temp(src));

        uicontrol(fig, 'Style', 'text', 'Units', 'normalized', ...
            'Position', [0.535 0.055 0.075 0.032], 'BackgroundColor', 'w', ...
            'HorizontalAlignment', 'right', 'String', 'screening:');
        edS = uicontrol(fig, 'Style', 'edit', 'Units', 'normalized', ...
            'Position', [0.615 0.06 0.055 0.038], 'BackgroundColor', 'w', ...
            'String', num2str(SCREENING, '%.3g'));
        set(edS, 'Callback', @(src, ~) on_screening(src));

        note = uicontrol(fig, 'Style', 'text', 'Units', 'normalized', ...
            'Position', [0.685 0.052 0.31 0.036], 'BackgroundColor', 'w', ...
            'HorizontalAlignment', 'left', 'String', '');

        solve_map(); redraw();

        function on_model(src)
            want = MODELS{get(src, 'Value')};
            try
                load_levels(want);
            catch err
                % put the popup back: the old levels are still on screen
                set(src, 'Value', max(1, find(strcmp(MODELS, model), 1)));
                set(note, 'String', one_line(err.message));
                return;
            end
            solve_map(); redraw();
        end

        function on_gamma(src)
            v = str2double(get(src, 'String')) * 1e-3;
            if ~isfinite(v) || v <= 0
                set(src, 'String', num2str(GAMMA0*1e3, '%.3g'));
                set(note, 'String', 'gamma0 must be a positive number of meV');
                return;
            end
            GAMMA0 = v; solve_map(); redraw();
        end

        function on_temp(src)
            v = str2double(get(src, 'String'));
            if ~isfinite(v) || v < 0
                set(src, 'String', num2str(TEMP_K, '%.3g'));
                set(note, 'String', 'T must be zero or a positive number of K');
                return;
            end
            TEMP_K = v; solve_map(); redraw();
        end

        function on_screening(src)
            v = str2double(get(src, 'String'));
            if ~isfinite(v) || v <= 0
                set(src, 'String', num2str(SCREENING, '%.3g'));
                set(note, 'String', 'screening must be a positive number');
                return;
            end
            SCREENING = v; solve_map(); redraw();
        end
    end

    function load_levels(want)
        % The levels file is all the ndos path needs.  Leaves `model`, `tag`
        % and `L` untouched if anything fails, so a bad pick cannot desync
        % the figure from its data.
        if ~isfield(tags, ['x' want])
            error('abc:model', 'model must be 6band, 6band_minimal or 2band');
        end
        t  = tags.(['x' want]);
        [Lnew, ff] = abc_datafile('levels', t, nlayers, '', stacking);
        need = {'energy_eV', 'n_levels', 'cnp_eV', 'n_m2', 'filling_moire', ...
                'energy_window_eV'};
        for q = 1:numel(need)
            if ~isfield(Lnew, need{q})
                error('abc:oldfile', ['%s has no %s, so it predates what ' ...
                    'this needs. Regenerate it.'], ff, need{q});
            end
        end
        L = Lnew; model = want; tag = t;
        fprintf('ndos   %s   %s\n', model, ff);
    end

    function solve_map()
        % E_F and DOS(E_F) over the whole (B, dU) grid, for the current
        % broadening and screening.
        %
        % This is the point of reading levels instead of a pre-baked dosmap.
        % The levels are eigenvalues of H(dU) and know nothing about the gate
        % or the linewidth, so ONE file serves every screening and every
        % gamma: only the E_F solve changes, and that is cheap.  Re-running
        % the eigenproblem per screening, which the Python map pipeline did,
        % measured about 2500x more work for an answer agreeing to 4e-6.
        %
        % n(mu) = deg * sum_i [CDF(mu - E_i) - CDF(cnp - E_i)] is monotonic
        % in mu, so a fixed-count bisection run over the entire grid at once
        % is both robust and fast.  NaN padding in energy_eV falls out
        % through 'omitnan'.  28 halvings take the bracket below 1e-9 eV,
        % far under any linewidth.
        tsolve = tic;
        if ~isempty(note) && isvalid(note)
            set(note, 'String', 'solving for E_F ...'); drawnow;
        end

        Bv = L.B_T(:);  nB = numel(Bv);  nU = numel(L.dU_eV);
        % Disorder broadening and Fermi-Dirac smearing, added in quadrature.
        %
        % Without the thermal term n(mu) is the T = 0 integral of the DOS, so
        % E_F steps between Landau indices far more abruptly than any real
        % measurement -- which is what makes the level-to-level transitions
        % look unphysically sharp.  -df/dE has standard deviation
        % pi*kB*T/sqrt(3) = 1.814*kB*T, i.e. 0.156 meV per kelvin, so a
        % Gaussian of that width stands in for it.
        %
        % The convolution of a Gaussian with -df/dE is not itself Gaussian,
        % so this is an approximation: it gets the width right and the
        % lineshape's far tail wrong.  Proportionate here, and it keeps the
        % closed form that makes the whole grid solvable in a second.
        gamD = gamma_of(GAMMA0, SCALING, Bv);         % disorder, (nB,1)
        sT   = (pi/sqrt(3)) * KB_EV * TEMP_K;         % thermal, scalar
        % Used for the DOS as well as the density, because what is plotted
        % is dn/dmu -- the compressibility a measurement sees -- not the
        % bare spectral function, and at finite T those differ.
        gam = sqrt(gamD.^2 + sT^2);
        deg = G_SPIN * NPHI_1T * Bv;                  % (nB,1)
        % The density actually imposed.  Screening scales the lever arm, so
        % a larger S holds a given dU at a HIGHER density -- equivalently, a
        % given filling is reached at a SMALLER dU, which is a different
        % Hamiltonian and so a genuinely different fan.
        ntar = (SCREENING * L.n_m2(:)).';             % (1,nU)
        cnp3 = reshape(L.cnp_eV(:), 1, nU, 1);
        W    = L.energy_window_eV - 1e-4;             % bisection bracket

        if TOP_LAYER && ~isfield(L, 'layer_weight')
            error('abc:nolayers', ['levels_%s_%dL.mat has no layer_weight, ' ...
                'so TOP_LAYER is unavailable. Regenerate it.'], tag, nlayers);
        end

        mu = nan(nB, nU);  Dw = nan(nB, nU);
        nmax = size(L.energy_eV, 3);
        % Chunk over B: the full (nB,nU,nmax) array runs to ~100 MB and the
        % bisection wants several temporaries of that size at once.
        step = max(1, floor(3e6 / max(1, nU*nmax)));
        for ib0 = 1:step:nB
            ib1 = min(nB, ib0+step-1);
            E  = L.energy_eV(ib0:ib1, :, :);              % (m,nU,nmax)
            gl = reshape(gam(ib0:ib1), [], 1, 1);
            dl = reshape(deg(ib0:ib1), [], 1);
            % the neutrality term does not move with mu, so hoist it out
            Ncnp = sum(cumshape(cnp3 - E, gl, LINESHAPE), 3, 'omitnan');

            lo = -W*ones(ib1-ib0+1, nU);  hi = W*ones(ib1-ib0+1, nU);
            for it = 1:28
                mid = 0.5*(lo + hi);
                N = dl .* (sum(cumshape(mid - E, gl, LINESHAPE), 3, ...
                               'omitnan') - Ncnp);
                below = N < ntar;
                lo(below) = mid(below);  hi(~below) = mid(~below);
            end
            m = 0.5*(lo + hi);

            % Unreachable: the target density lies outside what the stored
            % energy window can hold.  Mark it NaN rather than silently
            % returning the edge of the bracket, which would read as a
            % perfectly good DOS value sitting on a straight line.
            Nlo = dl .* (sum(cumshape(-W - E, gl, LINESHAPE), 3, ...
                             'omitnan') - Ncnp);
            Nhi = dl .* (sum(cumshape( W - E, gl, LINESHAPE), 3, ...
                             'omitnan') - Ncnp);
            m(~(Nlo <= ntar & ntar <= Nhi)) = NaN;
            mu(ib0:ib1, :) = m;

            sh = lineshape(m - E, gl, LINESHAPE);
            if TOP_LAYER
                sh = sh .* L.layer_weight(ib0:ib1, :, :, TOP);
            end
            Dw(ib0:ib1, :) = dl .* sum(sh, 3, 'omitnan');
        end

        [~, imid] = min(abs(Bv - median(Bv)));
        MAP = struct('B', Bv, 'fl', SCREENING*L.filling_moire(:), ...
                     'n_m2', SCREENING*L.n_m2(:), 'D', Dw/1e4, 'mu', mu, ...
                     'nbad', sum(~isfinite(mu(:))), 'npt', numel(mu), ...
                     'gEff', gam(imid), 'gEffB', Bv(imid), ...
                     'secs', toc(tsolve));
    end

    function redraw()
        Bv = MAP.B;  fl = MAP.fl;  n_m2 = MAP.n_m2;
        if isempty(B_LIM), bl = [min(Bv) max(Bv)]; else, bl = B_LIM; end
        keep = Bv >= bl(1) & Bv <= bl(2);
        if ~any(keep)
            set(note, 'String', 'B_LIM excludes every field in the file');
            return;
        end
        Bk = Bv(keep);
        D  = MAP.D(keep, :);

        lab = ['DOS at E_F' layer_tag(TOP_LAYER) '  (cm^{-2} eV^{-1})'];
        if NORMALISE
            D = D ./ median(D, 2, 'omitnan');
            lab = ['DOS at E_F' layer_tag(TOP_LAYER) ' / median at that field'];
        end

        cla(ax);
        % NOT imagesc.  The dU axis is refined near neutrality (0.42 meV steps
        % inside +-71 meV, 1.67 meV outside), and imagesc takes only the first
        % and last x and assumes even spacing -- it spreads the dense central
        % third evenly across the whole axis, so the fan slides out from under
        % the constant-nu lines, which are drawn at true coordinates.  pcolor
        % on cell edges is correct for an uneven grid and pixel-identical on
        % an even one.
        pcolor(ax, edges(fl), edges(Bk), pad(D)); shading(ax, 'flat');
        set(ax, 'YDir', 'normal');
        clim(ax, pct(D, [2 98]));
        colormap(ax, parula);
        if isempty(cb) || ~isvalid(cb), cb = colorbar(ax); end
        cb.Label.String = lab;
        hold(ax, 'on');

        % Constant Landau filling: lines through the origin, since a level
        % holds e*B/h states whatever the Hamiltonian does (Streda).  fl and
        % n_m2 carry the same screening factor, so A is exactly the moire
        % cell area and THE SLOPES DO NOT DEPEND ON SCREENING -- as they must
        % not.  Screening moves the fan, by changing the density each dU is
        % held at; it does not move these lines.
        % Limits first: the lines are drawn to the axes edge and labelled
        % where they leave it, so the box has to be known before the loop.
        if isempty(FILL_LIM), xr = [min(fl) max(fl)]; else, xr = FILL_LIM; end
        if isempty(B_FLOOR),  yr = [min(Bk) max(Bk)];
        else,                 yr = [B_FLOOR max(Bk)]; end
        xlim(ax, xr); ylim(ax, yr);
        set(ax, 'Color', NODATA);

        A = fl(end) / (n_m2(end) + eps);
        xmax = max(abs(xr));
        for v = NU_LINES
            sl = v*NPHI_1T*A;                 % x = sl*B, exactly
            % Drawn from the origin, not from the first field with data: the
            % whole point of a fan is that the lines meet at B = 0, and with
            % B_FLOOR = 0 that vertex is on screen.
            plot(ax, [0 sl*yr(2)], [0 yr(2)], '-', ...
                 'Color', [NU_COLOR NU_ALPHA], 'LineWidth', NU_LW);
            % Label where the line leaves the axes: the top edge if it gets
            % there, otherwise the side it exits through.
            if abs(sl*yr(2)) <= xmax
                lx = sl*yr(2); ly = yr(2); ha = 'center'; va = 'top';
            else
                lx = sign(sl)*xmax; ly = lx/sl; va = 'bottom';
                if sl > 0, ha = 'right'; else, ha = 'left'; end
            end
            if ly >= yr(1) && ly <= yr(2)
                text(ax, lx, ly, sprintf('%+d', v), 'Color', NU_COLOR, ...
                     'FontSize', NU_FS, 'FontWeight', 'bold', ...
                     'HorizontalAlignment', ha, 'VerticalAlignment', va);
            end
        end
        xline(ax, 0, '-', 'Color', [NU_COLOR NU_ALPHA], 'LineWidth', NU_LW);
        xlabel(ax, 'gate filling  (states per moire cell)');
        ylabel(ax, 'magnetic field  B  (T)');
        title(ax, {[stacklab '  ' strrep(model, '_', '\_') ':  dn/d\mu at E_F' ...
                    layer_tag(TOP_LAYER) '.   \gamma = ' ...
                    num2str(GAMMA0*1e3, '%.3g') ' meV' ...
                    scaling_tex(SCALING) ', ' LINESHAPE ...
                    ',  T = ' num2str(TEMP_K, '%.3g') ' K' ...
                    '.   white: constant Landau \nu'], ...
                   ['lever arm \times' num2str(SCREENING, '%.3g') ...
                    ' for screening,  E_F solved at that density.   ' ...
                    'effective width ' num2str(MAP.gEff*1e3, '%.2f') ...
                    ' meV at ' num2str(MAP.gEffB, '%.1f') ' T']});
        box(ax, 'on'); set(ax, 'Layer', 'top', 'TickDir', 'out');

        msg = sprintf('filling %.2f to %.2f,  E_F solved in %.1f s', ...
                      fl(1), fl(end), MAP.secs);
        if MAP.nbad > 0
            msg = sprintf(['%s;  %d of %d out of reach -- levels window is ' ...
                '+-%.0f meV, raise WINDOW and regenerate'], msg, ...
                MAP.nbad, MAP.npt, L.energy_window_eV*1e3);
        end
        set(note, 'String', msg);
        drawnow limitrate;
    end
end

% ======================================================================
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

function e = edges(c)
% Cell edges from cell centres: midpoints inside, half a cell at each end.
% Handles an uneven grid, which is the point.
c = c(:).';
if numel(c) == 1, e = [c-0.5, c+0.5]; return; end
m = 0.5*(c(1:end-1) + c(2:end));
e = [2*c(1)-m(1), m, 2*c(end)-m(end)];
end

function P = pad(D)
% pcolor with shading flat drops the last row and column, so grow the data by
% one of each to keep every cell visible.
P = D([1:end, end], [1:end, end]);
end

function s = layer_tag(top)
if top, s = ', top layer'; else, s = ''; end
end

function s = scaling_tex(scaling)
if strcmpi(scaling, 'sqrtb'), s = '\times\surd(B/1T)'; else, s = ''; end
end

function lim = pct(X, p)
% percentile without the Statistics Toolbox
v = sort(X(isfinite(X)));
if isempty(v), lim = [0 1]; return; end
i = max(1, min(numel(v), round(p/100 * numel(v))));
lim = [v(i(1)), v(i(2))];
if lim(2) <= lim(1), lim = [v(1), v(end)+eps]; end
end

function y = cumshape(x, g, shape)
% Integral of `lineshape` from -inf to x: the fraction of a level's weight
% lying below x.  n(mu) is built from this in closed form, so it costs one
% erfc per level rather than a quadrature.
switch lower(shape)
    case 'gaussian',   y = 0.5*erfc(-x./(g*sqrt(2)));
    case 'lorentzian', y = 0.5 + atan(x./g)/pi;
    otherwise, error('abc:shape', 'LINESHAPE must be gaussian or lorentzian');
end
end

function s = one_line(msg)
% collapse a multi-line error message so it fits the status strip
s = regexprep(msg, '\s+', ' ');
end
