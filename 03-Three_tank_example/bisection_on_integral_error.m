% bisection function used during non-updating transitions
function x_sol = bisection_on_integral_error(NN,State_1,yCoordinate,State_3,Point_A,Point_B,numLoops,Tolerance) 
% mybisectionFunc:  Find the x-coordinate corresponding to a specified
% y-coordinate using the bisection method.
% Edward Bras, 2023-03-03
    for cntr = 1:1:numLoops
        x_sol = (Point_A+Point_B)/2; % average of lower and upper bounds

        [term_1,~,~] = evaluate_controller_action_section(NN,State_1,Point_A,State_3);
        [term_2,~,~] = evaluate_controller_action_section(NN,State_1,x_sol,State_3);

        term_3 = term_2;             

        [term_4,~,~] = evaluate_controller_action_section(NN,State_1,Point_B,State_3);

        product_lower = ( term_1 - yCoordinate )*( term_2 - yCoordinate ); % product for first interval
        product_upper = ( term_3 - yCoordinate )*( term_4 - yCoordinate ); % product for second interval
        if product_lower < 0 
            Point_B = x_sol; % shift upper bound to the end of first interval
        elseif product_upper < 0
            Point_A = x_sol; % shift lower bound to the end of the first interval
        end
        if (Point_B - Point_A) <= Tolerance % break out of loop 
            %fprintf('tolerance break\n')
            break
        end 
    end % end number of iterations
    
end