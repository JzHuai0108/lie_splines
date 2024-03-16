function cmp_bias(bf1, bf2)
close all;
d1 = readmatrix(bf1);
d2 = readmatrix(bf2);

figure;
ax1 = subplot(3, 1, 1);
plot(d1(:, 1), d1(:, 2), 'r-'); hold on;
plot(d2(:, 1), d2(:, 2), 'g-');
legend('ref', 'est', 'Interpreter', 'none');

ax2 = subplot(3, 1, 2);
plot(d1(:, 1), d1(:, 3), 'r-'); hold on;
plot(d2(:, 1), d2(:, 3), 'g-');
legend('ref', 'est', 'Interpreter', 'none');

ax3 = subplot(3, 1, 3);
plot(d1(:, 1), d1(:, 4), 'r-'); hold on;
plot(d2(:, 1), d2(:, 4), 'g-');
legend('ref', 'est', 'Interpreter', 'none');
linkaxes([ax1, ax2, ax3], 'x');
title('accel bias');

figure;
ax1 = subplot(3, 1, 1);
plot(d1(:, 1), d1(:, 5), 'r-'); hold on;
plot(d2(:, 1), d2(:, 5), 'g-');
legend('ref', 'est', 'Interpreter', 'none');

ax2 = subplot(3, 1, 2);
plot(d1(:, 1), d1(:, 6), 'r-'); hold on;
plot(d2(:, 1), d2(:, 6), 'g-');
legend('ref', 'est', 'Interpreter', 'none');

ax3 = subplot(3, 1, 3);
plot(d1(:, 1), d1(:, 7), 'r-'); hold on;
plot(d2(:, 1), d2(:, 7), 'g-');
legend('ref', 'est', 'Interpreter', 'none');
linkaxes([ax1, ax2, ax3], 'x');
title('gyro bias');
end