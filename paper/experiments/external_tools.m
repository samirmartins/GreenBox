% External tools on the six benchmarks (paper, Results: comparison with established tools).
%
%   NonSysId (Gunawardena, Lang & He, JOSS 2025): iterative OFR term selection with simulation-based
%   model choice (MATLAB package, BSD-3, https://github.com/raj-gun/NonSysID)
%   MATLAB System Identification Toolbox: nlarx with polynomial regressors of the same degree and
%   lags (all monomials, no term selection), estimated by least squares
%
% Same data, same NARX structure (degree, ny, nu) as GreenBox for every benchmark, max-abs scaling,
% free-run simulation on the validation record. Results: paper/results/windows/external_tools.json
%
%   matlab -batch "addpath('paper/experiments'); external_tools('<path to NonSysID folder>')"

function external_tools(nonsysid_dir)
    here = fileparts(mfilename('fullpath'));
    root = fileparts(fileparts(here));
    addpath(nonsysid_dir);
    cfg = jsondecode(fileread(fullfile(here, 'external_config.json')));
    keys = fieldnames(cfg);
    out = struct();
    simdir = fullfile(root, 'paper', 'results', 'windows', 'external_sim');  % simulated validation output
    if ~exist(simdir, 'dir'); mkdir(simdir); end
    for i = 1:numel(keys)
        k = keys{i}; c = cfg.(k);
        [ue, ye, uv, yv] = load_example(fullfile(root, 'examples', c.file), c);
        su = max(abs(ue)); sy = max(abs(ye));            % max-abs scaling on estimation data, as GreenBox
        ue = ue / su; uv = uv / su; ye = ye / sy; yv = yv / sy;
        r = struct();
        % ---------------- NonSysId
        try
            t0 = tic;
            % NonSysId's stopping thresholds depend on the scale of the data: it is run on the original
            % (unscaled) signals, as in the package example; R^2 does not depend on the scale
            [model, ~, ~, ~, ~, best_nl] = NonSysID('ARX', ue * su, ye * sy, 1, c.ny, 1, c.nu, c.degree, 0, 1, 20, 4, ...
                [true, true], {'PRESS_thresh', 'PRESS_thresh'}, [1e-10, 10^0.9], 0, [1, 1], [0, 0]);  % settings of the package example
            close all
            secs = toc(t0);
            [~, yh] = model_simulation(model, uv * su, yv * sy, 20);
            ys = yh(:, 1) / sy; n = numel(ys); yt = yv(end - n + 1:end);
            r.NonSysId = metrics(yt, ys, sy, numel(model{5}), secs);
            writematrix(ys * sy, fullfile(simdir, [k '_NonSysId.csv']));
            r.NonSysId.nonlinear_model_selected = best_nl ~= 0;
        catch err
            r.NonSysId = struct('error', err.message);
        end
        % ---------------- System Identification Toolbox (nlarx, polynomial regressors)
        try
            t0 = tic;
            ze = iddata(ye, ue, 1); zv = iddata(yv, uv, 1);
            ze.OutputName = {'y1'}; ze.InputName = {'u1'}; zv.OutputName = {'y1'}; zv.InputName = {'u1'};
            R = linearRegressor({'y1', 'u1'}, {1:c.ny, 1:c.nu});
            for d = 2:c.degree
                P = polynomialRegressor({'y1', 'u1'}, {1:c.ny, 1:c.nu}, d);
                P.AllowVariableMix = true; P.AllowLagMix = true;
                R = [R; P]; %#ok<AGROW>
            end
            sys = nlarx(ze, R, idLinear);
            secs = toc(t0);
            L = max(c.ny, c.nu);
            x0 = data2state(sys, zv(1:L));                       % initial state from the first L samples
            ysim = sim(sys, zv.u(L + 1:end), simOptions('InitialCondition', x0));
            r.SITB_nlarx = metrics(yv(L + 1:end), ysim(:), sy, numel(getreg(sys)) + 1, secs);
            writematrix(ysim(:) * sy, fullfile(simdir, [k '_SITB_nlarx.csv']));
        catch err
            r.SITB_nlarx = struct('error', err.message);
        end
        out.(k) = r;
        fprintf('%-20s NonSysId: %s | SITB: %s\n', k, show(r.NonSysId), show(r.SITB_nlarx));
    end
    fid = fopen(fullfile(root, 'paper', 'results', 'windows', 'external_tools.json'), 'w');
    fwrite(fid, jsonencode(out, 'PrettyPrint', true)); fclose(fid);
end

function [ue, ye, uv, yv] = load_example(file, c)
    T = readtable(file);
    if strcmp(c.mode, 'split')
        u = T{:, 1}; y = T{:, 2}; n = c.n_train;
        ue = u(1:n); ye = y(1:n); uv = u(n + 1:end); yv = y(n + 1:end);
    else
        ue = rmmissing(T.uEst); ye = rmmissing(T.yEst); uv = rmmissing(T.uVal); yv = rmmissing(T.yVal);
    end
end

function m = metrics(y, ys, sy, terms, secs)
    if any(~isfinite(ys)) || max(abs(ys)) > 1e6 * max(abs(y))
        m = struct('terms', terms, 'val_r2', NaN, 'val_rmse_phys', NaN, 'diverged', true, 'seconds', secs);
        return
    end
    e = y - ys;
    m = struct('terms', terms, 'val_r2', 1 - sum(e .^ 2) / sum((y - mean(y)) .^ 2), ...
               'val_rmse_phys', sqrt(mean(e .^ 2)) * sy, 'diverged', false, 'seconds', secs);
end

function s = show(m)
    if isfield(m, 'error'); s = ['error: ' m.error(1:min(end, 60))];
    elseif m.diverged; s = sprintf('%d terms, diverged', m.terms);
    else; s = sprintf('%d terms, R2 %.4f', m.terms, m.val_r2); end
end
