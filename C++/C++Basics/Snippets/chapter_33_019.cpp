#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <cstddef>   // offsetof

struct Particle
{
    int id;
    double position[3];
    float mass;
};

MPI_Datatype make_particle_type()
{
    int lengths[3]{ 1, 3, 1 };
    MPI_Aint offsets[3]{ offsetof(Particle, id), offsetof(Particle, position), offsetof(Particle, mass) };
    MPI_Datatype types[3]{ MPI_INT, MPI_DOUBLE, MPI_FLOAT };

    MPI_Datatype tmp, particle_type;
    MPI_Type_create_struct(3, lengths, offsets, types, &tmp);
    MPI_Type_create_resized(tmp, 0, sizeof(Particle), &particle_type);   // include trailing padding
    MPI_Type_free(&tmp);
    MPI_Type_commit(&particle_type);
    return particle_type;
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    MPI_Datatype particle_type{ make_particle_type() };
    std::vector<Particle> particles(3);

    if (rank == 0)
    {
        for (int i{ 0 }; i < 3; ++i)
            particles[i] = { 100 + i, { 1.0 * i, 2.0 * i, 3.0 * i }, 0.5f * (i + 1) };
        MPI_Send(particles.data(), 3, particle_type, 1, 0, MPI_COMM_WORLD);
        std::print("sizeof(Particle) = {} bytes: 4 + 24 + 4 = 32 bytes of data, plus padding\n", sizeof(Particle));
    }
    else if (rank == 1)
    {
        MPI_Recv(particles.data(), 3, particle_type, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        for (const auto& p : particles)
            std::print("rank 1: particle {} at ({}, {}, {}), mass {}\n", p.id, p.position[0], p.position[1], p.position[2], p.mass);
    }

    MPI_Type_free(&particle_type);
    MPI_Finalize();
    return 0;
}
