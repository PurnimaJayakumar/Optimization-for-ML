
function [opt, cost, iters, theta_history] = conjugate_gradient(X, y, theta0, theta_history, lambda)

    N = length(y);

    % Ridge regression Hessian and right-hand side
    H = (1/N)*(X'*X) + lambda*eye(size(X,2));
    b = (1/N)*(X'*y);

    % Initialisation
    theta = theta0;
    r = b - H*theta;
    d = r;

    for i = 1:10000

        if norm(r) < 1e-6
            break
        end

        % Step size
        alpha = (r'*r)/(d'*H*d);

        % Update parameters
        theta = theta + alpha*d;

        % Update residual
        r_new = r - alpha*H*d;

        % Update conjugate direction
        beta = (r_new'*r_new)/(r'*r);
        d = r_new + beta*d;

        r = r_new;

        theta_history(:,end+1) = theta;

    end

    opt = theta;

    % Ridge objective function
    error = X*theta-y;
    cost = (1/(2*N))*(error'*error) ...
           + (lambda/2)*(theta'*theta);

    iters = i;

end
