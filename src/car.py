import pygame
import math
import numpy as np

class Car:
    def __init__(self, x, y, angle=0.0):
        self.x = float(x)
        self.y = float(y)
        self.angle = float(angle)  # in degrees
        self.velocity = 0.0
        
        # Car properties
        self.max_velocity = 10.0
        self.min_velocity = -2.0
        self.acceleration = 0.5
        self.friction = 0.1
        self.turn_speed = 4.0
        self.car_width = 20
        self.car_length = 40
        self.color = (0, 0, 255) # Blue
        
        # Ray casting properties
        self.num_rays = 5
        self.ray_length = 200.0
        # Angles relative to car's current angle: e.g., for 5 rays: -90, -45, 0, 45, 90
        # If num_rays > 1, evenly distribute from -90 to 90
        if self.num_rays > 1:
            self.ray_angles = np.linspace(-90, 90, self.num_rays).tolist()
        else:
            self.ray_angles = [0.0]
            
        self.distances = [self.ray_length] * self.num_rays
        self.ray_hits = [] # to store hit coordinates for rendering

    def accelerate(self):
        self.velocity += self.acceleration
        if self.velocity > self.max_velocity:
            self.velocity = self.max_velocity

    def brake(self):
        self.velocity -= self.acceleration
        if self.velocity < self.min_velocity:
            self.velocity = self.min_velocity

    def turn(self, direction):
        # direction should be -1 for left, 1 for right
        # Only allow turning if moving
        if abs(self.velocity) > 0.1:
            self.angle += direction * self.turn_speed
            self.angle %= 360

    def update(self):
        # Apply friction
        if self.velocity > 0:
            self.velocity -= self.friction
            if self.velocity < 0:
                self.velocity = 0
        elif self.velocity < 0:
            self.velocity += self.friction
            if self.velocity > 0:
                self.velocity = 0

        # Update position
        rad_angle = math.radians(self.angle)
        self.x += math.cos(rad_angle) * self.velocity
        self.y += math.sin(rad_angle) * self.velocity

    def get_corners(self):
        rad_angle = math.radians(self.angle)
        cos_a = math.cos(rad_angle)
        sin_a = math.sin(rad_angle)
        
        hw = self.car_width / 2.0
        hl = self.car_length / 2.0
        
        corners = [
            (self.x + cos_a * hl - sin_a * hw, self.y + sin_a * hl + cos_a * hw), # Front left
            (self.x + cos_a * hl + sin_a * hw, self.y + sin_a * hl - cos_a * hw), # Front right
            (self.x - cos_a * hl + sin_a * hw, self.y - sin_a * hl - cos_a * hw), # Back right
            (self.x - cos_a * hl - sin_a * hw, self.y - sin_a * hl + cos_a * hw)  # Back left
        ]
        return corners

    def check_collision(self, walls):
        corners = self.get_corners()
        
        # Check intersection between car edges and walls
        edges = [
            (corners[0], corners[1]),
            (corners[1], corners[2]),
            (corners[2], corners[3]),
            (corners[3], corners[0])
        ]
        
        for wall in walls:
            wx1, wy1, wx2, wy2 = wall
            wall_seg = ((wx1, wy1), (wx2, wy2))
            
            for edge in edges:
                if self._line_intersect(edge[0], edge[1], wall_seg[0], wall_seg[1]):
                    return True
        return False

    def cast_rays(self, walls):
        self.distances = []
        self.ray_hits = []
        
        for ray_offset in self.ray_angles:
            ray_angle_rad = math.radians(self.angle + ray_offset)
            end_x = self.x + math.cos(ray_angle_rad) * self.ray_length
            end_y = self.y + math.sin(ray_angle_rad) * self.ray_length
            
            min_dist = self.ray_length
            closest_point = (end_x, end_y)
            
            for wall in walls:
                wx1, wy1, wx2, wy2 = wall
                intersect = self._line_intersect((self.x, self.y), (end_x, end_y), (wx1, wy1), (wx2, wy2), return_point=True)
                
                if intersect:
                    ix, iy = intersect
                    dist = math.hypot(ix - self.x, iy - self.y)
                    if dist < min_dist:
                        min_dist = dist
                        closest_point = (ix, iy)
                        
            self.distances.append(min_dist)
            self.ray_hits.append(closest_point)
            
        return self.distances

    def _line_intersect(self, p1, p2, p3, p4, return_point=False):
        # Coordinates
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
        x4, y4 = p4

        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if den == 0:
            return None if return_point else False

        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / den

        if 0 <= t <= 1 and 0 <= u <= 1:
            if return_point:
                px = x1 + t * (x2 - x1)
                py = y1 + t * (y2 - y1)
                return (px, py)
            return True
        return None if return_point else False

    def draw(self, surface):
        corners = self.get_corners()
        pygame.draw.polygon(surface, self.color, corners)
        
        # Cast rays visually
        for point in self.ray_hits:
            pygame.draw.line(surface, (0, 255, 0), (self.x, self.y), point, 1)
            pygame.draw.circle(surface, (255, 0, 0), (int(point[0]), int(point[1])), 3)
