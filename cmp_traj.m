function cmp_traj(fn, fn1)
close all;
d = readmatrix(fn);
% xid = find(abs(d(:, 2)) > 100);
% fprintf('warn: abnormal pose at\n');
% fprintf('%.5f, ', d(xid, 1));
% fprintf('\n');
% d(xid, :) = [];
figure;
plot3(d(:, 2), d(:, 3), d(:, 4), 'r-'); hold on;
d2 = readmatrix(fn1);
plot3(d2(:, 2), d2(:, 3), d2(:, 4), 'g-');
plot3(d(1, 2), d(1, 3), d(1, 4), 'bo');
plot3(d(end, 2), d(end, 3), d(end, 4), 'bs');
[~, f1, ~] = fileparts(fn);
[~, f2, ~] = fileparts(fn1);
legend(f1, f2, 'start', 'end', 'Interpreter', 'none');
axis equal; grid on;
xlabel('x'); ylabel('y'); zlabel('z');
title('Positions');

figure;
ax1 = subplot(4, 1, 1);
plot(d(:, 1), d(:, 5), 'r-'); hold on;
plot(d2(:, 1), d2(:, 5), 'g-');
legend(f1, f2, 'Interpreter', 'none');
xlabel('t'); ylabel('qx');
title('Quaternions');
ax2 = subplot(4, 1, 2);
plot(d(:, 1), d(:, 6), 'r-'); hold on;
plot(d2(:, 1), d2(:, 6), 'g-');
legend(f1, f2, 'Interpreter', 'none');
xlabel('t'); ylabel('qy');
ax3 = subplot(4, 1, 3);
plot(d(:, 1), d(:, 7), 'r-'); hold on;
plot(d2(:, 1), d2(:, 7), 'g-');
legend(f1, f2, 'Interpreter', 'none');
xlabel('t'); ylabel('qz');
ax4 = subplot(4, 1, 4);
plot(d(:, 1), d(:, 8), 'r-'); hold on;
plot(d2(:, 1), d2(:, 8), 'g-');
legend(f1, f2, 'Interpreter', 'none');
xlabel('t'); ylabel('qw');

linkaxes([ax1, ax2, ax3, ax4], 'x');

end
