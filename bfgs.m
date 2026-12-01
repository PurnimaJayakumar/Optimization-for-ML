
function [opt, cost, iters, theta_history] = bfgs(X, y, theta0, alpha, theta_history, lambda)

    N = length(y);
    theta = theta0;
    p = length(theta);

    Ridge_Cost = @(theta) ...
        (1/(2*N))*(X*theta-y)'*(X*theta-y) ...
        + (lambda/2)*(theta'*theta);

    Ridge_Grad = @(theta) ...
        (1/N)*X'*(X*theta-y) + lambda*theta;

    % Initial inverse Hessian approximation
    B = eye(p);

    % Line search parameters
    rho = 0.5;
    c = 1e-4;
    tol = 1e-6;
    maxIter = 10000;

    for i = 1:maxIter

        grad = Ridge_Grad(theta);

        if norm(grad) < tol
            break
        end

        % Search direction
        d = -B*grad;

        % Ensure descent direction
        if grad'*d >= 0
            B = eye(p);
            d = -grad;
        end

        % Armijo backtracking line search
        step = alpha;
        J = Ridge_Cost(theta);

        while Ridge_Cost(theta + step*d) > ...
                J + c*step*(grad'*d)

            step = rho*step;

            if step < 1e-12
                break
            end
        end

        if step < 1e-12
            break
        end

        % Update parameters
        theta_new = theta + step*d;
        grad_new = Ridge_Grad(theta_new);

        % Calculate parameter and gradient differences
        s = theta_new - theta;
        z = grad_new - grad;

        % Update inverse Hessian approximation
        sy = s'*z;

        if sy > 1e-12*norm(s)*norm(z)
            I = eye(p);
            B = (I - (s*z')/sy)*B* ...
                (I - (z*s')/sy) + (s*s')/sy;
        end

        theta = theta_new;
        theta_history(:,end+1) = theta;

    end

    opt = theta;
    cost = Ridge_Cost(theta);
    iters = i;

end
