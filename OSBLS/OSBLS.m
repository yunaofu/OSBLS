function best_acc = OSBLS(X_label, Y_label, X_unlabel, Y_unlabel, opts)
if ~isfield(opts, 'kmMaxInner')
    opts.kmMaxInner = 10;
end
validateattributes(opts.kmMaxInner, {'numeric'}, {'scalar', 'positive', 'integer', 'finite'});
rng(opts.seed);

[~, X_label, Y_label, X_unlabel, Y_unlabel] = process_data( ...
    X_label', Y_label, X_unlabel', Y_unlabel, opts.pretreatMode);

c = opts.c;
n_U = size(X_unlabel, 2);
Y_label = Y_label(:);
assert(all(ismember(1:c, Y_label)), 'OSBLS:MissingClass', ...
    'Each class must have at least one labeled sample.');

data.n_L = size(X_label, 2);
data.Y0 = [onehot(Y_label, c); ones(n_U, c) / c];
data.C0 = [Y_label; zeros(n_U, 1)];
data.Y_unlabel = Y_unlabel(:);
data.A = build_nodes(zscore(X_label)', zscore(X_unlabel)', opts);
data.At = data.A';
data.AAt = data.A * data.At;

best_acc = 0;
for alpha = opts.alphaLib(:).'
    for beta = opts.betaLib(:).'
        for lambda = opts.lambdaLib(:).'
            acc = solve(data, opts, alpha, beta, lambda);
            best_acc = max(best_acc, acc);
        end
    end
end
end

function A = build_nodes(train_x, test_x, opts)
N1 = opts.N1;
N2 = opts.N2;
Ns = N1 * opts.Ng;
n_L = size(train_x, 1);
n_U = size(test_x, 1);
X1 = [train_x, 0.1 * ones(n_L, 1)];
X1_test = [test_x, 0.1 * ones(n_U, 1)];
features = zeros(n_L, Ns);
features_test = zeros(n_U, Ns);

for i = 1:opts.Ng
    cols = N1 * (i - 1) + 1:N1 * i;
    Wr = 2 * rand(size(X1, 2), N1) - 1;
    Ws = sparse_bls(mapminmax(X1 * Wr), X1)';
    [F, settings] = mapminmax((X1 * Ws)', 0, 1);
    features(:, cols) = F';
    features_test(:, cols) = mapminmax('apply', (X1_test * Ws)', settings)';
end

X2 = [features, 0.1 * ones(n_L, 1)];
X2_test = [features_test, 0.1 * ones(n_U, 1)];
if Ns >= N2
    wh = orth(2 * rand(Ns + 1, N2) - 1);
else
    wh = orth(2 * rand(Ns + 1, N2)' - 1)';
end
enhance = X2 * wh;
scale = opts.s / max(enhance(:));
A = [features, tansig(enhance * scale); ...
     features_test, tansig(X2_test * wh * scale)]';
end

function best_acc = solve(data, opts, alpha, beta, lambda)
[d, n] = size(data.A);
c = opts.c;
idxU = data.n_L + 1:n;
Y = data.Y0;
P = 2 * Y - 1;
P(idxU, :) = 0;
S = zeros(n, c);

[W, ~, ~] = svd(rand(d, c), 'econ');
AtW = data.At * W;
H = AtW;
[C, centers] = update_partition(H, data.C0, data.n_L, c, opts.kmMaxInner);
globalMean = mean(H, 1);
prevObj = inf;
best_acc = 0;

for iter = 1:opts.maxIter
    H = (AtW + alpha * (Y + P .* S) - beta * globalMean ...
        + 2 * beta * centers(C, :)) / (1 + alpha + 2 * beta);
    [C, centers] = update_partition(H, C, data.n_L, c, opts.kmMaxInner);
    globalMean = mean(H, 1);

    rowNorms = sqrt(sum(W.^2, 2) + eps);
    D = diag(0.5 ./ rowNorms);
    W_cand = GPI(data.AAt + lambda * D, data.A * H);
    AtW_cand = data.At * W_cand;
    residual = norm(AtW - H, 'fro')^2;
    penalty = sum(rowNorms);
    candResidual = norm(AtW_cand - H, 'fro')^2;
    candPenalty = sum(sqrt(sum(W_cand.^2, 2) + eps));
    if candResidual + lambda * candPenalty <= residual + lambda * penalty
        W = W_cand;
        AtW = AtW_cand;
        residual = candResidual;
        penalty = candPenalty;
    end

    S_U = S(idxU, :);
    G_U = 1 + 2 * S_U;
    T_U = (H(idxU, :) + S_U) ./ G_U;
    Y(idxU, :) = EProjSimplex_weighted(T_U, G_U.^2);
    P = 2 * Y - 1;

    S(:) = 0;
    mask = abs(P) > eps;
    S(mask) = max(0, (H(mask) - Y(mask)) ./ P(mask));
    R = Y + P .* S;

    fisher = norm(H, 'fro')^2;
    for k = 1:c
        H_k = H(C == k, :);
        center = centers(k, :);
        fisher = fisher + norm(H_k - center, 'fro')^2 ...
            - size(H_k, 1) * norm(center - globalMean)^2;
    end
    obj = residual + alpha * norm(H - R, 'fro')^2 + lambda * penalty + beta * fisher;

    [~, prediction] = max(R(idxU, :), [], 2);
    acc = nnz(prediction == data.Y_unlabel) / numel(idxU);
    best_acc = max(best_acc, acc);
    if abs(obj - prevObj) < 1e-3
        break;
    end
    prevObj = obj;
end
end

function W = sparse_bls(A, B)
lambda = 1e-3;
m = size(A, 2);
W = zeros(m, size(B, 2));
U = W;
L1 = eye(m) / (A' * A + eye(m));
L2 = L1 * A' * B;
for i = 1:50
    C = L2 + L1 * (W - U);
    V = C + U;
    W = max(V - lambda, 0) - max(-V - lambda, 0);
    U = U + C - W;
end
end
