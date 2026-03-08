g% LRGEA_LSMOP1_MO.m
% Multi-objective extension of LRGEA (low-budget reliability-gated EA)
% Problem: LSMOP1 (Cheng et al., 2017)
% Objectives: M (default 3)
% Dimension: D (default 10000)
% Total FE: 10000
%
% Selection: Non-dominated sorting + shift-based density (calFitness)
% Gating: two-representative reliability gating using Tchebycheff scalarization

clear; clc; rng(1);

%% ===== Problem settings (LSMOP1) =====
M  = 3;         % objectives
D  = 10000;     % decision variables (user requested)
nk = 5;         % number of subcomponents per group (default)

[lower, upper, sublen, len] = LSMOP1_Setting(M, D, nk);

project = @(x) min(max(x, lower), upper);

FE_budget = 10000;

%% ===== Algorithm parameters =====
P  = 40;        % small population for MOEA (P=10 is too small for MO); keep moderate but still low
K1 = 12;        % coarse templates
K2 = 4;         % refined templates
rho = 0.30;     % exploration offspring fraction
lambda_cap = 34;

% Sparse mutation template size
s_mut = 200;    % active coordinates per mutation (black-box friendly for LSO)
s_div = 200;    % subspace size for choosing diversity representative

% Step-size per active coordinate
sigma = 0.20;
sigma_min = 1e-4;
sigma_max = 0.50;

% Step-size adaptation target (based on "significant improvement" count)
succ_target = 0.20;

%% ===== Initialization =====
X = repmat(lower, P, 1) + rand(P, D) .* repmat(upper - lower, P, 1);
PopObj = LSMOP1_CalObj(X, M, D, nk, sublen, len);
FE = P;

[FrontNo, ~] = NDSort(PopObj, P);
SDE = calFitness(PopObj);

fprintf('Init: FE=%d, ND=%d\n', FE, sum(FrontNo==1));

gen = 0;
while FE < FE_budget
    gen = gen + 1;
    rem = FE_budget - FE;
    if rem <= 0, break; end

    % Per-generation budget allocation (K1 + K2 + lambda)
    K1g = min(K1, rem);
    K2g = min(K2, max(0, rem - K1g));
    lambdag = min(lambda_cap, max(0, rem - K1g - K2g));

    if K1g < 4 || lambdag < 6
        % tight endgame: just generate a few offspring from random parents
        lambdag = max(1, rem);
        O = zeros(lambdag, D);
        for t = 1:lambdag
            p = randi(P);
            child = project(X(p,:) + sparse_mutation(D, s_mut, sigma));
            O(t,:) = child;
        end
        OObj = LSMOP1_CalObj(O, M, D, nk, sublen, len);
        FE = FE + lambdag;

        % Environmental selection to size P
        [X, PopObj] = EnvironmentalSelection([X;O], [PopObj;OObj], P);
        [FrontNo, ~] = NDSort(PopObj, P);

        fprintf('Gen %d (tight): FE=%d, ND=%d, sigma=%.3g\n', gen, FE, sum(FrontNo==1), sigma);
        continue;
    end

    % ===== Representatives =====
    % Rep1: one solution from first front with best SDE (least crowded)
    [FrontNo, ~] = NDSort(PopObj, P);
    SDE = calFitness(PopObj);

    F1 = find(FrontNo == 1);
    if isempty(F1), F1 = 1:P; end
    [~, idxBestSDE] = max(SDE(F1));
    rep1 = F1(idxBestSDE);

    % Rep2: diversity representative by subspace distance (decision space)
    S = randperm(D, s_div);
    diffs = X(:,S) - X(rep1,S);
    dist = sqrt(sum(diffs.^2,2));
    [~, rep2] = max(dist);

    x1 = X(rep1,:); f1 = PopObj(rep1,:);
    x2 = X(rep2,:); f2 = PopObj(rep2,:);

    % ===== Scalarization for gating (one random weight vector per generation) =====
    w = rand(1, M);
    w = w ./ sum(w);

    g = @(f) max(w .* f);   % Tchebycheff (minimization)

    g1 = g(f1);
    g2 = g(f2);

    % ===== Propose K1 sparse mutation templates (indices only) =====
    IDX = zeros(K1g, s_mut, 'uint32');
    for k = 1:K1g
        IDX(k,:) = uint32(randperm(D, s_mut));
    end

    % ===== Coarse probe on rep1 (K1 FE) =====
    delta1 = zeros(K1g,1);
    for k = 1:K1g
        child = x1;
        id = double(IDX(k,:));
        child(id) = child(id) + sigma * randn(1, s_mut);
        child = project(child);

        fchild = LSMOP1_CalObj(child, M, D, nk, sublen, len);
        FE = FE + 1;

        delta1(k) = g(fchild) - g1;
        if FE >= FE_budget, break; end
    end
    if FE >= FE_budget, break; end

    [~, ord] = sort(delta1, 'ascend');
    top = ord(1:min(K2g, numel(ord)));
    IDX2 = IDX(top,:);
    delta1_top = delta1(top);

    % ===== Refined probe on rep2 (K2 FE) =====
    delta2 = zeros(numel(top),1);
    for j = 1:numel(top)
        child = x2;
        id = double(IDX2(j,:));
        child(id) = child(id) + sigma * randn(1, s_mut);
        child = project(child);

        fchild = LSMOP1_CalObj(child, M, D, nk, sublen, len);
        FE = FE + 1;

        delta2(j) = g(fchild) - g2;
        if FE >= FE_budget, break; end
    end
    if FE >= FE_budget, break; end

    % ===== Two-channel gating =====
    % exploit: improves both reps in scalarized sense
    % explore: improves rep2 and does not significantly hurt rep1
    eps_safe = 0.5 * median(abs(delta1_top) + 1e-12);

    is_exploit = (delta1_top < 0) & (delta2 < 0);
    is_explore = (delta2 < 0) & (delta1_top <= eps_safe);

    F_ex = IDX2(is_exploit,:);
    F_sp = IDX2(is_explore,:);

    if isempty(F_ex) && isempty(F_sp)
        % fallback: take best template as exploration and shrink sigma
        F_sp = IDX2(1,:);
        sigma = max(sigma/2, sigma_min);
    end

    % ===== Offspring generation (lambda FE) =====
    lambdag = min(lambdag, FE_budget - FE);
    lambda_sp = floor(rho*lambdag);
    lambda_ex = lambdag - lambda_sp;

    O = zeros(lambdag, D);

    % Parent choice: bias exploit offspring toward first front
    F1 = find(FrontNo == 1);
    if isempty(F1), F1 = 1:P; end

    succ = 0;
    % "Significant improvement" threshold based on current scalarization spread
    gvals = arrayfun(@(i) g(PopObj(i,:)), 1:P);
    impr_tau = 1e-6 * max(1, abs(median(gvals)));

    % exploit offspring
    for t = 1:lambda_ex
        p = F1(randi(numel(F1)));
        base = X(p,:); baseg = g(PopObj(p,:));

        tmpl = pick_template(F_ex, F_sp, s_mut, D);
        id = double(tmpl);

        child = base;
        child(id) = child(id) + sigma*(0.7+0.6*rand) * randn(1,s_mut);
        child = project(child);

        fchild = LSMOP1_CalObj(child, M, D, nk, sublen, len);
        FE = FE + 1;

        O(t,:) = child;

        if (baseg - g(fchild)) > impr_tau
            succ = succ + 1;
        end
        if FE >= FE_budget, break; end
    end
    if FE >= FE_budget, O = O(1:t,:); end

    % explore offspring
    if FE < FE_budget
        for t2 = 1:lambda_sp
            p = randi(P);
            base = X(p,:); baseg = g(PopObj(p,:));

            tmpl = pick_template_explore(F_sp, s_mut, D);
            id = double(tmpl);

            child = base;
            child(id) = child(id) + sigma*(1.0+1.5*rand) * randn(1,s_mut);
            child = project(child);

            fchild = LSMOP1_CalObj(child, M, D, nk, sublen, len);
            FE = FE + 1;

            O(lambda_ex+t2,:) = child;

            if (baseg - g(fchild)) > impr_tau
                succ = succ + 1;
            end
            if FE >= FE_budget, break; end
        end
    end

    % Evaluate offspring objectives in a batch (for selection)
    O = O(1:min(size(O,1), max(1, size(O,1))), :);
    OObj = LSMOP1_CalObj(O, M, D, nk, sublen, len);  % vectorized

    % Environmental selection
    [X, PopObj] = EnvironmentalSelection([X;O], [PopObj;OObj], P);

    [FrontNo, ~] = NDSort(PopObj, P);

    % Step-size adaptation (based on scalarized significant improvements)
    succ_rate = succ / max(1, size(O,1));
    if succ_rate > succ_target
        sigma = min(sigma*1.12, sigma_max);
    else
        sigma = max(sigma*0.88, sigma_min);
    end

    if mod(gen,10)==0 || FE>=FE_budget
        fprintf('Gen %d: FE=%d, ND=%d, sigma=%.3g, succ=%.2f\n', ...
            gen, FE, sum(FrontNo==1), sigma, succ_rate);
    end
end

fprintf('Done: FE=%d\n', FE);

%% ========================= Functions =========================
function [lower, upper, sublen, len] = LSMOP1_Setting(M, D, nk)
    lower = zeros(1, D);
    upper = [ones(1, M-1), 10.*ones(1, D-M+1)];

    % Logistic map based allocation (as in PlatEMO implementation)
    c = 3.8*0.1*(1-0.1);
    for i = 1 : M-1
        c = [c, 3.8*c(end)*(1-c(end))]; %#ok<AGROW>
    end
    sublen = floor(c./sum(c) * (D - M + 1) / nk);
    len = [0, cumsum(sublen*nk)];
end

function PopObj = LSMOP1_CalObj(PopDec, M, D, nk, sublen, len)
    % Accepts PopDec as (N x D) or (1 x D)
    if isvector(PopDec)
        PopDec = PopDec(:)'; %#ok<NASGU>
        PopDec = reshape(PopDec, 1, []);
    end
    N = size(PopDec,1);

    X = PopDec;
    % Variable linkage transformation
    X(:,M:D) = (1 + repmat((M:D)./D, N, 1)) .* X(:,M:D) - repmat(X(:,1)*10, 1, D-M+1);

    G = zeros(N, M);
    for i = 1 : 2 : M
        for j = 1 : nk
            st = len(i) + M - 1 + (j-1)*sublen(i) + 1;
            ed = len(i) + M - 1 + j*sublen(i);
            if st <= ed
                G(:,i) = G(:,i) + sum(X(:,st:ed).^2, 2); % Sphere
            end
        end
    end
    for i = 2 : 2 : M
        for j = 1 : nk
            st = len(i) + M - 1 + (j-1)*sublen(i) + 1;
            ed = len(i) + M - 1 + j*sublen(i);
            if st <= ed
                G(:,i) = G(:,i) + sum(X(:,st:ed).^2, 2); % Sphere
            end
        end
    end
    G = G ./ repmat(sublen, N, 1) ./ nk;

    PopObj = (1+G) .* fliplr(cumprod([ones(N,1), X(:,1:M-1)],2)) .* [ones(N,1), 1 - X(:,M-1:-1:1)];
end

function Fitness = calFitness(PopObj)
    % Shift-based density from your snippet (larger is better)
    N      = size(PopObj,1);
    fmax   = max(PopObj,[],1);
    fmin   = min(PopObj,[],1);
    PopObj = (PopObj - repmat(fmin,N,1)) ./ repmat(fmax - fmin + 1e-12, N, 1);

    Dis = inf(N);
    for i = 1:N
        SPopObj = max(PopObj, repmat(PopObj(i,:), N, 1));
        for j = [1:i-1, i+1:N]
            Dis(i,j) = norm(PopObj(i,:) - SPopObj(j,:));
        end
    end
    Fitness = min(Dis, [], 2);
end

function [FrontNo, MaxFNo] = NDSort(PopObj, N)
    % Fast non-dominated sorting for small/moderate populations
    [M,~] = size(PopObj);
    FrontNo = inf(M,1);
    Dominate = cell(M,1);
    DomCount = zeros(M,1);

    for p = 1:M
        for q = p+1:M
            pDomq = all(PopObj(p,:) <= PopObj(q,:)) && any(PopObj(p,:) < PopObj(q,:));
            qDomp = all(PopObj(q,:) <= PopObj(p,:)) && any(PopObj(q,:) < PopObj(p,:));
            if pDomq
                Dominate{p}(end+1) = q; %#ok<AGROW>
                DomCount(q) = DomCount(q) + 1;
            elseif qDomp
                Dominate{q}(end+1) = p; %#ok<AGROW>
                DomCount(p) = DomCount(p) + 1;
            end
        end
    end

    front = 1;
    current = find(DomCount==0);
    FrontNo(current) = front;

    while ~isempty(current)
        next = [];
        for p = current'
            for q = Dominate{p}
                DomCount(q) = DomCount(q) - 1;
                if DomCount(q) == 0
                    FrontNo(q) = front + 1;
                    next(end+1) = q; %#ok<AGROW>
                end
            end
        end
        front = front + 1;
        current = next;
    end

    MaxFNo = front - 1;
    % If need only N solutions, sorting still returns all fronts; selection handles truncation.
end

function [Dec, Obj] = EnvironmentalSelection(Dec, Obj, N)
% Non-dominated sorting + SDE (shift-based density) truncation

    [FrontNo, ~] = NDSort(Obj, N);

    chosen = [];
    f = 1;

    while numel(chosen) + sum(FrontNo == f) <= N
        chosen = [chosen; find(FrontNo == f)]; %#ok<AGROW>
        f = f + 1;
        if f > max(FrontNo(~isinf(FrontNo))) + 1
            break;
        end
    end

    if numel(chosen) < N
        last = find(FrontNo == f);
        if isempty(last)
            % Fallback (should rarely happen)
            last = setdiff(1:size(Obj,1), chosen);
        end

        FitnessAll = calFitness(Obj([chosen; last], :));
        FitLast    = FitnessAll(numel(chosen)+1:end);

        % keep larger fitness (less crowded)
        [~, ord] = sort(FitLast, 'descend');
        pick = last(ord(1:(N - numel(chosen))));
        chosen = [chosen; pick]; %#ok<AGROW>
    end

    Dec = Dec(chosen, :);
    Obj = Obj(chosen, :);
end


function step = sparse_mutation(D, s_mut, sigma)
    step = zeros(1, D);
    idx = randperm(D, s_mut);
    step(idx) = sigma * randn(1, s_mut);
end

function tmpl = pick_template(F_ex, F_sp, s_mut, D)
    if ~isempty(F_ex)
        tmpl = F_ex(randi(size(F_ex,1)), :);
    elseif ~isempty(F_sp)
        tmpl = F_sp(randi(size(F_sp,1)), :);
    else
        tmpl = uint32(randperm(D, s_mut));
    end
end

function tmpl = pick_template_explore(F_sp, s_mut, D)
    if ~isempty(F_sp)
        tmpl = F_sp(randi(size(F_sp,1)), :);
    else
        tmpl = uint32(randperm(D, s_mut));
    end
end
