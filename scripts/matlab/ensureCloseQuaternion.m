function qlist = ensureCloseQuaternion(qlist)
% qlist N x 4, each row xyzw or wxyz
for i=2:size(qlist, 1)
    if norm(qlist(i, :) - qlist(i-1, :)) > norm(qlist(i, :) + qlist(i-1, :))
        qlist(i, :) = -qlist(i, :);
    end
end
end
