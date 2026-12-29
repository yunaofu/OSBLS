function Y = EProjSimplex_weighted(V, Wt)
[m, c] = size(V);
[breakpoints, order] = sort(Wt .* V, 2, 'descend');
rows = (1:m)';
idx = rows + m * (order - 1);
thresholds = (cumsum(V(idx), 2) - 1) ./ cumsum(1 ./ Wt(idx), 2);

valid = breakpoints > thresholds;
valid(:, 1) = true;
[~, k] = max(valid .* (1:c), [], 2);
theta = thresholds(sub2ind([m, c], rows, k));
Y = max(0, V - theta ./ Wt);
end
