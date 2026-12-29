function W = GPI(A, B, s)
if nargin < 3
    s = 1;
end

[m, k] = size(B);
if m < k
    error('GPI:InvalidSize', 'B must have at least as many rows as columns.');
end
A = max(A, A');

if s == 0
    alpha = abs(eigs(A, 1));
elseif s == 1
    v = rand(m, 1);
    for i = 1:10
        Av = A * v;
        scale = norm(Av, 2);
        if scale == 0
            break;
        end
        v = Av ./ scale;
    end
    alpha = abs(v' * A * v);
else
    error('GPI:InvalidMethod', 's must be 0 (eigs) or 1 (power iteration).');
end

W = orth(rand(m, k));
shifted = 2 * (alpha * eye(m) - A);
linear = 2 * B;
prevObj = inf;
for i = 1:150
    M = shifted * W + linear;
    [U, ~, V] = svd(M, 'econ');
    W = U * V';
    obj = trace(W' * A * W - 2 * W' * B);
    if abs(prevObj - obj) < 1e-3
        break;
    end
    prevObj = obj;
end
end
