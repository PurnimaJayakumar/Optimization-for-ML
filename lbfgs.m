
function [opt, cost, iters, theta_history] = lbfgs(X, y, theta0, alpha, theta_history, lambda)

    N = length(y);
    theta = theta0;
    p = length(theta);

    Ridge_Cost = @(theta) ...
        (1/(2*N))*(X*theta-y)'*(X*theta-y) ...
        + (lambda/2)*(theta'*theta);

    Ridge_Grad = @(theta) ...
        (1/N)*X'*(X*theta-y) + lambda*theta;

    % L-BFGS parameters
    m = 10;
    S = zeros(p,m);
    Y = zeros(p,m);
    memory = 0;

    rho = 0.5;
    c = 1e-4;
    tol = 1e-6;
    maxIter = 10000;

    for i = 1:maxIter

        grad = Ridge_Grad(theta);

        if norm(grad) < tol
            break
        end

        % Two-loop recursion: first loop
        q = grad;
        a = zeros(memory,1);
        r_values = zeros(memory,1);

        for j = memory:-1:1
            s = S(:,j);
            z = Y(:,j);

            r_values(j) = 1/(z'*s);
            a(j) = r_values(j)*(s'*q);
            q = q - a(j)*z;
        end

        % Initial inverse Hessian scaling
        if memory > 0
            s = S(:,memory);
            z = Y(:,memory);
            gamma = (s'*z)/(z'*z);
        else
            gamma = 1;
        end

        r = gamma*q;

        % Two-loop recursion: second loop
        for j = 1:memory
            s = S(:,j);
            z = Y(:,j);

            b = r_values(j)*(z'*r);
            r = r + s*(a(j)-b);
        end

        % Search direction
        d = -r;

        % Ensure descent direction
        if grad'*d >= 0
            d = -grad;
            memory = 0;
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

        % Update parameters and gradient
        theta_new = theta + step*d;
        grad_new = Ridge_Grad(theta_new);

        s = theta_new - theta;
        z = grad_new - grad;

        % Store curvature information
        if s'*z > 1e-12*norm(s)*norm(z)

            if memory < m
                memory = memory + 1;
                S(:,memory) = s;
                Y(:,memory) = z;
            else
                S(:,1:m-1) = S(:,2:m);
                Y(:,1:m-1) = Y(:,2:m);

                S(:,m) = s;
                Y(:,m) = z;
            end

        end

        theta = theta_new;
        theta_history(:,end+1) = theta;

    end

    opt = theta;
    cost = Ridge_Cost(theta);
    iters = i;

end
