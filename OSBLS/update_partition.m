function [C, centers] = update_partition(H, C, n_L, c, maxInner)
idxU = (n_L + 1:size(H, 1))';
H_U = H(idxU, :);
dist = zeros(numel(idxU), c);
centers = class_centers(H, C, c);

for inner = 1:maxInner
    for k = 1:c
        dist(:, k) = sum((H_U - centers(k, :)).^2, 2);
    end

    current = C(idxU);
    [minDist, next] = min(dist, [], 2);

    assigned = find(current > 0);
    prevDist = dist(sub2ind(size(dist), assigned, current(assigned)));
    nearest = minDist(assigned);
    keep = assigned(prevDist <= nearest + 1e-12 * max(1, nearest));
    next(keep) = current(keep);

    if isequal(next, current)
        break;
    end
    C(idxU) = next;
    centers = class_centers(H, C, c);
end
end

function centers = class_centers(H, C, c)
centers = zeros(c, size(H, 2), 'like', H);
for k = 1:c
    centers(k, :) = mean(H(C == k, :), 1);
end
end
